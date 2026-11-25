#!/usr/bin/env bash
# AUTONMI's live dashboard, for the user who runs it: an OpenTelemetry collector, Prometheus and
# Grafana with AUTONMI's dashboard (and Jaeger for the sampled traces, with Docker), on ports of the
# user's own. The agent processes stream to the collector (autonmi-launch --otlp); Prometheus also
# scrapes the model servers' own metrics.
#
#     live/stack.sh up [FLEET]     start it; with FLEET, scrape the model servers in FLEET/endpoints
#     live/stack.sh scrape FLEET   scrape a fleet's servers (again after its model job is requeued)
#     live/stack.sh env            the environment a campaign needs: source it, then autonmi-launch --otlp
#     live/stack.sh status         whether it runs, and where Grafana is
#     live/stack.sh down [-v]      stop it; -v also drops Prometheus's and Grafana's data
#
# The runtime (LIVE_RUNTIME): Docker where `docker info` answers, else Apptainer, as on HPC nodes,
# with the same images (pulled once into LIVE_IMAGES, ~/.cache/autonmi-live).
#
# Ports: each user gets ten from 20000 + (uid % 4000) * 10, as in Flowgentic's stack, which takes the
# first three; this one takes the next: Grafana on the sixth (GRAFANA_PORT), the collector's OTLP/HTTP
# on the seventh (OTLP_HTTP_PORT), and under Apptainer Prometheus on the eighth (PROMETHEUS_PORT).
# Grafana listens on GRAFANA_BIND, the collector on BIND_ADDRESS, both 127.0.0.1 unless set; Prometheus
# on 127.0.0.1 only. Set BIND_ADDRESS to the node's address on the cluster's network when campaigns run
# on other nodes.
#
# Privacy on a shared node, where a port on 127.0.0.1 is open to every user of the node: Grafana asks
# for a login (anonymous viewers only with GRAFANA_ANONYMOUS=true), the collector for a token, and
# Prometheus for a password. The three secrets are made once and kept, readable by the user only, in
# the state directory (AUTONMI_LIVE_STATE, ~/.local/state/autonmi-live), with the data. Under Apptainer
# the services share the node's network, so there is no Jaeger (its query port has no login) and the
# agents send metrics only. Nothing uses TLS: reach Grafana from elsewhere through an SSH tunnel.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
state=${AUTONMI_LIVE_STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/autonmi-live}
images=${LIVE_IMAGES:-${XDG_CACHE_HOME:-$HOME/.cache}/autonmi-live}
mkdir -p "$state"
chmod 700 "$state"

COLLECTOR_IMAGE=otel/opentelemetry-collector-contrib:0.165.0
PROMETHEUS_IMAGE=prom/prometheus:v3.16.0
GRAFANA_IMAGE=grafana/grafana:13.3.1

die() {
	echo "stack.sh: $*" >&2
	exit 1
}

secret() { # a random secret kept in $state/$1, made on first use
	local file="$state/$1"
	if [ ! -s "$file" ]; then
		(umask 077 && openssl rand -hex 24 > "$file")
	fi
	cat "$file"
}

bcrypt_hash() { # the bcrypt hash of the password on stdin, for Prometheus's basic auth
	local py=${LIVE_PYTHON:-python3}
	if "$py" -c 'import bcrypt' 2> /dev/null; then
		"$py" -c 'import bcrypt, sys; print(bcrypt.hashpw(sys.stdin.read().strip().encode(), bcrypt.gensalt()).decode())'
	elif command -v htpasswd > /dev/null; then
		htpasswd -niB autonmi | cut -d: -f2-
	else
		die "Prometheus's password needs a bcrypt hash: give LIVE_PYTHON a Python with bcrypt, or install htpasswd"
	fi
}

base=$((20000 + ($(id -u) % 4000) * 10))
export GRAFANA_PORT=${GRAFANA_PORT:-$((base + 5))}
export OTLP_HTTP_PORT=${OTLP_HTTP_PORT:-$((base + 6))}
export PROMETHEUS_PORT=${PROMETHEUS_PORT:-$((base + 7))}
export BIND_ADDRESS=${BIND_ADDRESS:-127.0.0.1}
export GRAFANA_BIND=${GRAFANA_BIND:-127.0.0.1}
export GRAFANA_ANONYMOUS=${GRAFANA_ANONYMOUS:-false}
export LIVE_STATE=$state
export LIVE_UID LIVE_GID
LIVE_UID=$(id -u)
LIVE_GID=$(id -g)
export COMPONENT_DASHBOARDS=${COMPONENT_DASHBOARDS:-$state/components}
mkdir -p "$COMPONENT_DASHBOARDS"

runtime=${LIVE_RUNTIME:-}
if [ -z "$runtime" ] && [ -s "$state/runtime" ]; then
	runtime=$(cat "$state/runtime")  # the running stack's
fi
if [ -z "$runtime" ]; then
	if command -v docker > /dev/null && docker info > /dev/null 2>&1; then
		runtime=docker
	elif command -v apptainer > /dev/null; then
		runtime=apptainer
	else
		die "needs Docker or Apptainer"
	fi
fi

secrets() {
	export GRAFANA_ADMIN_PASSWORD OTLP_TOKEN PROMETHEUS_PASSWORD
	GRAFANA_ADMIN_PASSWORD=${GRAFANA_ADMIN_PASSWORD:-$(secret grafana-admin-password)}
	OTLP_TOKEN=${OTLP_TOKEN:-$(secret otlp-token)}
	PROMETHEUS_PASSWORD=$(secret prometheus-password)
	mkdir -p "$state/prometheus/data" "$state/grafana" "$state/run"
	if [ ! -s "$state/prometheus/web.yaml" ]; then
		local hash
		hash=$(bcrypt_hash <<< "$PROMETHEUS_PASSWORD")
		(umask 077 && printf 'basic_auth_users:\n  autonmi: %s\n' "$hash" > "$state/prometheus/web.yaml")
	fi
	[ -e "$state/prometheus/vllm-targets.json" ] || echo '[]' > "$state/prometheus/vllm-targets.json"
	[ -e "$state/prometheus/vllm-api-key" ] || (umask 077 && echo none > "$state/prometheus/vllm-api-key")
}

agent_env() {
	local host=$BIND_ADDRESS
	[ "$host" = 0.0.0.0 ] && host=$(hostname)
	echo "export OTEL_EXPORTER_OTLP_ENDPOINT=http://$host:$OTLP_HTTP_PORT"
	echo "export OTEL_EXPORTER_OTLP_HEADERS=Authorization=Bearer%20$OTLP_TOKEN"
	if [ "$runtime" = apptainer ]; then
		echo "export OTEL_TRACES_EXPORTER=none  # no trace store under Apptainer"
	fi
}

grafana_url() {
	echo "http://$GRAFANA_BIND:$GRAFANA_PORT"
}

# --- Docker --------------------------------------------------------------------------------------

compose() {
	docker compose -p "autonmi-live-$(id -un)" -f "$here/compose.yaml" "$@"
}

# --- Apptainer -----------------------------------------------------------------------------------

sif() { # the image's SIF, pulled once
	local file="$images/$1.sif"
	if [ ! -s "$file" ]; then
		mkdir -p "$images"
		apptainer pull --force "$file" "docker://$2" >&2
	fi
	echo "$file"
}

start() { # name, then apptainer exec's arguments; the service's secrets come as APPTAINERENV_*
	local name=$1
	shift
	setsid nohup apptainer exec --contain --cleanenv "$@" >> "$state/run/$name.log" 2>&1 < /dev/null &
	echo $! > "$state/run/$name.pid"
}

running() { # name
	local pid
	pid=$(cat "$state/run/$1.pid" 2> /dev/null) || return 1
	kill -0 "$pid" 2> /dev/null
}

stop() { # name
	local pid
	pid=$(cat "$state/run/$1.pid" 2> /dev/null) || return 0
	kill -TERM -- "-$pid" 2> /dev/null || kill -TERM "$pid" 2> /dev/null || true
	for _ in $(seq 30); do
		kill -0 "$pid" 2> /dev/null || break
		sleep 1
	done
	kill -KILL -- "-$pid" 2> /dev/null || true
	rm -f "$state/run/$1.pid"
}

apptainer_up() {
	local collector prometheus grafana
	collector=$(sif otelcol-contrib-0.165.0 "$COLLECTOR_IMAGE")
	prometheus=$(sif prometheus-3.16.0 "$PROMETHEUS_IMAGE")
	grafana=$(sif grafana-13.3.1 "$GRAFANA_IMAGE")
	local prom_url="http://127.0.0.1:$PROMETHEUS_PORT"
	running prometheus || start prometheus \
		--bind "$here:/autonmi-live-conf:ro" --bind "$state/prometheus:/autonmi-live" "$prometheus" \
		/bin/prometheus --config.file=/autonmi-live-conf/prometheus.yaml --web.config.file=/autonmi-live/web.yaml \
		--storage.tsdb.path=/autonmi-live/data --storage.tsdb.retention.time=15d --web.enable-otlp-receiver \
		--web.listen-address="127.0.0.1:$PROMETHEUS_PORT"
	running collector || (
		export APPTAINERENV_OTLP_TOKEN=$OTLP_TOKEN APPTAINERENV_PROMETHEUS_PASSWORD=$PROMETHEUS_PASSWORD
		export APPTAINERENV_OTLP_HTTP_LISTEN="$BIND_ADDRESS:$OTLP_HTTP_PORT" APPTAINERENV_PROMETHEUS_URL=$prom_url
		start collector --bind "$here:/autonmi-live-conf:ro" "$collector" \
			/otelcol-contrib --config=/autonmi-live-conf/collector.yaml
	)
	running grafana || (
		export APPTAINERENV_GF_SECURITY_ADMIN_PASSWORD=$GRAFANA_ADMIN_PASSWORD
		export APPTAINERENV_GF_AUTH_ANONYMOUS_ENABLED=$GRAFANA_ANONYMOUS
		export APPTAINERENV_GF_SERVER_HTTP_ADDR=$GRAFANA_BIND APPTAINERENV_GF_SERVER_HTTP_PORT=$GRAFANA_PORT
		export APPTAINERENV_GF_PATHS_DATA=/autonmi-live-grafana APPTAINERENV_GF_PATHS_LOGS=/autonmi-live-grafana/logs
		export APPTAINERENV_GF_PATHS_PLUGINS=/autonmi-live-grafana/plugins
		export APPTAINERENV_GF_PATHS_PROVISIONING=/autonmi-live-provisioning
		export APPTAINERENV_GF_ANALYTICS_REPORTING_ENABLED=false APPTAINERENV_GF_ANALYTICS_CHECK_FOR_UPDATES=false
		export APPTAINERENV_GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES=false APPTAINERENV_GF_NEWS_NEWS_FEED_ENABLED=false
		export APPTAINERENV_GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH=/autonmi-live-dashboards/AUTONMI/autonmi.json
		export APPTAINERENV_PROMETHEUS_URL=$prom_url APPTAINERENV_PROMETHEUS_PASSWORD=$PROMETHEUS_PASSWORD
		start grafana --bind "$here/grafana/provisioning:/autonmi-live-provisioning:ro" \
			--bind "$here/dashboards:/autonmi-live-dashboards:ro" \
			--bind "$COMPONENT_DASHBOARDS:/autonmi-live-components:ro" \
			--bind "$state/grafana:/autonmi-live-grafana" "$grafana" /run.sh
	)
}

listening() { # host port: whether a process accepts connections there
	(exec 3<> "/dev/tcp/$1/$2") 2> /dev/null
}

check_ports() { # under Apptainer, before anything starts: each service's port is free
	# The services share the node's network. On a port another process holds, the service would exit
	# while that process answered in its place, given the collector's token or Grafana's password.
	local name host port var
	for spec in "prometheus 127.0.0.1 PROMETHEUS_PORT" "collector $BIND_ADDRESS OTLP_HTTP_PORT" \
		"grafana $GRAFANA_BIND GRAFANA_PORT"; do
		read -r name host var <<< "$spec"
		port=${!var}
		running "$name" && continue  # this stack's own, from an earlier `up`
		[ "$host" = 0.0.0.0 ] && host=127.0.0.1
		if listening "$host" "$port"; then
			die "port $port on $host is in use by another process: the $name would not start there; set $var"
		fi
	done
}

wait_ready() { # Grafana's health, and the collector refusing a request without its token
	local code
	for _ in $(seq 120); do
		if [ "$runtime" = apptainer ]; then  # each one this stack started, still running
			for s in prometheus collector grafana; do
				running "$s" || die "$s exited at its start; its log: $state/run/$s.log ('stack.sh down' stops the rest)"
			done
		fi
		code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://$BIND_ADDRESS:$OTLP_HTTP_PORT/v1/metrics" || true)
		if [ "$code" = 401 ] && curl -sf "$(grafana_url)/api/health" > /dev/null; then
			return 0
		fi
		sleep 1
	done
	die "not ready after 120 s; logs: $([ "$runtime" = docker ] && echo 'docker compose logs' || echo "$state/run/")"
}

# --- the model servers -----------------------------------------------------------------------------

scrape() { # FLEET: Prometheus scrapes the servers in FLEET/endpoints, with FLEET/api-key
	local fleet=${1:?usage: stack.sh scrape FLEET}
	[ -s "$fleet/endpoints" ] || die "no $fleet/endpoints yet"
	local targets
	targets=$(sed -E 's#^https?://##; s#/.*$##' "$fleet/endpoints")
	if [ "$runtime" = docker ]; then  # servers on this machine, seen from Prometheus's container
		targets=$(sed -E 's#^(localhost|127\.0\.0\.1):#host.docker.internal:#' <<< "$targets")
	fi
	local list
	list=$(awk 'NF { printf "%s\"%s\"", sep, $1; sep = ", " }' <<< "$targets")
	mkdir -p "$state/prometheus"
	printf '[{"targets": [%s], "labels": {"fleet": "%s"}}]\n' "$list" "$(basename "$fleet")" \
		> "$state/prometheus/vllm-targets.json.tmp"
	mv "$state/prometheus/vllm-targets.json.tmp" "$state/prometheus/vllm-targets.json"
	if [ -s "$fleet/api-key" ]; then
		(umask 077 && cp "$fleet/api-key" "$state/prometheus/vllm-api-key.tmp")
		mv "$state/prometheus/vllm-api-key.tmp" "$state/prometheus/vllm-api-key"
	fi
	echo "Prometheus scrapes $(wc -l <<< "$targets" | tr -d ' ') model server(s) of $(basename "$fleet")"
}

case "${1:-up}" in
up)
	[ "$runtime" = apptainer ] && check_ports
	secrets
	echo "$runtime" > "$state/runtime"
	if [ "$runtime" = docker ]; then
		compose up -d
	else
		apptainer_up
	fi
	(umask 077 && agent_env > "$state/agents.env")
	wait_ready
	[ -n "${2:-}" ] && scrape "$2"
	echo "Grafana: $(grafana_url) (admin, password in $state/grafana-admin-password), with $runtime"
	echo "Agent processes: source $state/agents.env (or \`stack.sh env\`), then autonmi-launch --otlp"
	;;
scrape)
	scrape "${2:-}"
	;;
env)
	[ -s "$state/agents.env" ] || die "not started: stack.sh up"
	cat "$state/agents.env"
	;;
status)
	if [ "$runtime" = docker ]; then
		secrets  # compose.yaml asks for them
		compose ps
	else
		for s in prometheus collector grafana; do
			running "$s" && echo "$s: running" || echo "$s: stopped"
		done
	fi
	echo "Grafana: $(grafana_url)"
	;;
down)
	shift
	if [ "$runtime" = docker ]; then
		secrets
		compose down "$@"
	else
		for s in grafana collector prometheus; do stop "$s"; done
	fi
	rm -f "$state/runtime" "$state/agents.env"
	if [ "${1:-}" = -v ]; then
		rm -rf "$state/prometheus/data" "$state/grafana"
	fi
	;;
*)
	echo "usage: $0 up [FLEET] | scrape FLEET | env | status | down [-v]" >&2
	exit 2
	;;
esac
