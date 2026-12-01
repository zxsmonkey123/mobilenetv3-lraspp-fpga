param([Parameter(Mandatory)][string]$Bsp,[string]$SdkRoot='D:/Xilinx/SDK/2018.3',[string]$Out)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$Bsp=(Resolve-Path -LiteralPath $Bsp).Path
if (!$Out) { $Out=Join-Path $root 'runs/firmware' }
if (!(Test-Path -LiteralPath "$Bsp/include/xparameters.h") -or !(Test-Path -LiteralPath "$Bsp/lib/libxil.a")) { throw 'Expected a standalone Cortex-A9 BSP' }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out=(Resolve-Path -LiteralPath $Out).Path
$gcc=Join-Path $SdkRoot 'gnu/aarch32/nt/gcc-arm-none-eabi/bin/arm-none-eabi-gcc.exe'
$cpu=@('-mcpu=cortex-a9','-mfpu=vfpv3','-mfloat-abi=hard')
$objects=foreach ($unit in 'board_main','inference') {
    $obj=Join-Path $Out "$unit.o"
    & $gcc @cpu '-DOPT13_PACKED_STEM=1' -Wall -O3 -c "-I$Bsp/include" -o $obj "$root/board/$unit.c"
    if ($LASTEXITCODE) { throw "Compiler failed for $unit" }
    $obj
}
& $gcc @cpu '-Wl,-build-id=none' "-specs=$root/board/Xilinx.spec" "-Wl,-T,$root/board/lscript.ld" "-L$Bsp/lib" -o "$Out/mobilenet.elf" @objects '-Wl,--start-group,-lxil,-lgcc,-lc,--end-group'
if ($LASTEXITCODE) { throw 'ELF link failed' }
Get-FileHash -Algorithm SHA256 -LiteralPath "$Out/mobilenet.elf"
