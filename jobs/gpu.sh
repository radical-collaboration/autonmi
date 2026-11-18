# Sourced by jobs/model.sh: the GPU vendor's commands, so that the model job runs on NVIDIA (CUDA)
# or AMD (ROCm) GPUs. Everything else is vendor-neutral: the campaign reaches vLLM over HTTP.
#
# The vendor is RASCAL_GPU_VENDOR (nvidia or amd) when set, otherwise the first tool found of
# nvidia-smi, amd-smi and rocm-smi. RASCAL_GPU_SMI names AMD's tool (amd-smi or rocm-smi).
#
#   gpu_inventory      the GPUs the job sees: index, name, total memory
#   gpu_devices        the job's GPUs, comma-separated, as the scheduler gave them
#   gpu_visible DEVS   NAME=VALUE words that give one server the GPUs DEVS, a comma-separated subset
#                      of gpu_devices
#   gpu_sampler        every GPU's utilization and memory every second, until killed: the GPU log
#                      that rascal.launch.campaign.gpu_summary reads
#
# NVIDIA: the job's GPUs are CUDA_VISIBLE_DEVICES, and each server gets its own in it; the log is
# nvidia-smi's CSV, with a timestamp per line.
# AMD: Slurm gives the job its GPUs in ROCR_VISIBLE_DEVICES (else HIP_VISIBLE_DEVICES or
# CUDA_VISIBLE_DEVICES, which HIP also reads). Each server gets its own GPUs in
# ROCR_VISIBLE_DEVICES, which the ROCm runtime applies first, and sees them as 0 to k-1 in
# CUDA_VISIBLE_DEVICES, which vLLM's ROCm build reads, and in HIP_VISIBLE_DEVICES: vLLM refuses to
# start when HIP's and CUDA's differ, and Ray wants HIP's beside ROCR's. The log is amd-smi's CSV
# (rocm-smi's where amd-smi is missing), each line stamped with the time it was read, as nvidia-smi
# stamps its own. amd-smi's watch mode adds a timestamp of its own (epoch seconds) in some
# versions, writes its header again every second and ends lines with CR LF; the reader copes.

gpu_vendor() {
	if [ -n "${RASCAL_GPU_VENDOR:-}" ]; then
		echo "$RASCAL_GPU_VENDOR"
	elif command -v nvidia-smi > /dev/null; then
		echo nvidia
	elif command -v amd-smi > /dev/null || command -v rocm-smi > /dev/null; then
		echo amd
	else
		echo none
	fi
}

RASCAL_GPU_VENDOR=$(gpu_vendor)
if [ "$RASCAL_GPU_VENDOR" = amd ] && [ -z "${RASCAL_GPU_SMI:-}" ]; then
	if command -v amd-smi > /dev/null; then RASCAL_GPU_SMI=amd-smi; else RASCAL_GPU_SMI=rocm-smi; fi
fi
export RASCAL_GPU_VENDOR RASCAL_GPU_SMI

gpu_inventory() {
	case $RASCAL_GPU_VENDOR in
	nvidia) nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader ;;
	amd)
		if [ "$RASCAL_GPU_SMI" = amd-smi ]; then
			amd-smi static --asic --vram --csv
		else
			rocm-smi --showproductname --showmeminfo vram --csv
		fi
		;;
	*) echo "no GPU tool found (nvidia-smi, amd-smi or rocm-smi)" >&2 ;;
	esac
}

gpu_devices() {
	case $RASCAL_GPU_VENDOR in
	amd) echo "${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}}" ;;
	*) echo "${CUDA_VISIBLE_DEVICES:-0}" ;;
	esac
}

gpu_visible() { # DEVS
	local devs=$1 n k local_ids=
	case $RASCAL_GPU_VENDOR in
	amd)
		IFS=, read -ra n <<< "$devs"
		for (( k = 0; k < ${#n[@]}; k++ )); do local_ids+=${local_ids:+,}$k; done
		echo "ROCR_VISIBLE_DEVICES=$devs HIP_VISIBLE_DEVICES=$local_ids CUDA_VISIBLE_DEVICES=$local_ids"
		;;
	*) echo "CUDA_VISIBLE_DEVICES=$devs" ;;
	esac
}

# Put the time each line was read in front of it, as nvidia-smi writes its timestamps (to the second).
_gpu_stamp() {
	local line
	while IFS= read -r line; do
		line=${line%$'\r'}
		[ -n "$line" ] && printf '%(%Y/%m/%d %H:%M:%S)T, %s\n' -1 "$line"
	done
	return 0
}

gpu_sampler() {
	case $RASCAL_GPU_VENDOR in
	nvidia)
		exec nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1
		;;
	amd)
		if [ "$RASCAL_GPU_SMI" = amd-smi ]; then
			# amd-smi is Python: unbuffered, so that its lines reach the stamp as they are written
			PYTHONUNBUFFERED=1 amd-smi monitor --gfx --vram-usage --csv --watch 1 | _gpu_stamp
		else
			while :; do
				rocm-smi --showuse --showmemuse --showmeminfo vram --csv | _gpu_stamp
				sleep 1
			done
		fi
		;;
	*) exec sleep infinity ;;
	esac
}
