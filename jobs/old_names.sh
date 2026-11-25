# Sourced after local.env: the demo's settings were named RASCAL_*. Each AUTONMI_<X>
# that is unset takes RASCAL_<X>'s value (exported if the old one was), with a warning.
for _old in $(compgen -v RASCAL_); do
	_new=AUTONMI_${_old#RASCAL_}
	if [ -z "${!_new+x}" ]; then
		echo "warning: $_old is now $_new: rename it in jobs/local.env or the environment" >&2
		case $(declare -p "$_old") in
		"declare -a"*) # an array (AUTONMI_DRAGON_ARGS): every element
			declare -n _from=$_old _to=$_new
			_to=("${_from[@]}")
			unset -n _from _to
			;;
		"declare -x"*)
			printf -v "$_new" '%s' "${!_old}"
			export "${_new?}"
			;;
		*) printf -v "$_new" '%s' "${!_old}" ;;
		esac
	fi
done
unset _old _new
