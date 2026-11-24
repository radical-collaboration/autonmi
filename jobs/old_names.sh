# Sourced after local.env: the demo's settings were named RASCAL_* until 25 Nov 2026. Each AUTONMI_<X>
# that is unset takes RASCAL_<X>'s value (exported if the old one was), with a warning.
for _old in $(compgen -v RASCAL_); do
	_new=AUTONMI_${_old#RASCAL_}
	if [ -z "${!_new+x}" ]; then
		echo "warning: $_old is now $_new: rename it in jobs/local.env or the environment" >&2
		printf -v "$_new" '%s' "${!_old}"
		case $(declare -p "$_old") in "declare -x"*) export "${_new?}" ;; esac
	fi
done
unset _old _new
