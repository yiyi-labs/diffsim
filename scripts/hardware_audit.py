import ctypes,os,json,platform,subprocess
from pathlib import Path
class Memory(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('available',ctypes.c_ulonglong),('total_page',ctypes.c_ulonglong),('available_page',ctypes.c_ulonglong),('total_virtual',ctypes.c_ulonglong),('available_virtual',ctypes.c_ulonglong),('extended',ctypes.c_ulonglong)]
m=Memory();m.length=ctypes.sizeof(m)
if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):raise OSError('Memory query failed')
root=Path(__file__).resolve().parents[1]
r={'cpu':os.environ.get('PROCESSOR_IDENTIFIER'),'logical_cpus':os.cpu_count(),'ram_gib':m.total/2**30,'available_ram_gib':m.available/2**30,
   'node':subprocess.run(['node','--version'],capture_output=True,text=True).stdout.strip(),'platform':platform.platform()}
(root/'artifacts/hardware.json').write_text(json.dumps(r,indent=2),encoding='utf-8');print(r)
