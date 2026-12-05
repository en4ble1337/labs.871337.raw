#!/bin/bash
# Speed limits of <gpu-host>: host RAM (STREAM), PCIe host<->device (nvbandwidth), NVMe (fio).
# Run only when downloads/builds are finished and the GPU is idle.
set -u
OUT=/opt/setup/bw
mkdir -p $OUT
idle_check() {
  echo "--- idle check $(date -Is)"
  uptime
  nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw,pstate,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  ps -eo pid,pcpu,comm --sort=-pcpu | head -5
}
{
idle_check
echo "=== STREAM (OMP_NUM_THREADS=12)"
for i in 1 2 3; do
  echo "--- STREAM run $i $(date -Is)"
  OMP_NUM_THREADS=12 /opt/bench/stream/stream
done
idle_check
echo "=== nvbandwidth"
for i in 1 2 3; do
  echo "--- nvbandwidth run $i $(date -Is)"
  /opt/bench/nvbandwidth/build/nvbandwidth -t host_to_device_memcpy_ce device_to_host_memcpy_ce host_to_device_memcpy_sm device_to_host_memcpy_sm
done
idle_check
echo "=== fio"
F=/models/fio-testfile
df -B1 /
fio --name=seqread_1m --filename=$F --size=4G --rw=read --bs=1M --direct=1 --ioengine=libaio --iodepth=16 --numjobs=1 --runtime=30 --time_based --group_reporting
fio --name=randread_4k_qd32x4 --filename=$F --size=4G --rw=randread --bs=4k --direct=1 --ioengine=libaio --iodepth=32 --numjobs=4 --runtime=30 --time_based --group_reporting
fio --name=randread_4k_qd1 --filename=$F --size=4G --rw=randread --bs=4k --direct=1 --ioengine=libaio --iodepth=1 --numjobs=1 --runtime=30 --time_based --group_reporting
rm -f $F; ls -la $F 2>&1
idle_check
echo BW_DONE
} > $OUT/bandwidth.log 2>&1
