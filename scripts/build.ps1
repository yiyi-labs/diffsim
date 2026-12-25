# Run only to rebuild the included Windows x64 numerical kernels from source.
$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    foreach ($target in @('th/zoh','spnode/filter','spnode/tes')) {
        # The archived training solver uses FMA. The two observation kernels do not.
        $numeric = @('-ffp-contract=off')
        if ($target -eq 'th/zoh') { $numeric = @('-march=x86-64-v3','-ffp-contract=fast') }
        & g++ -std=c++17 -Wall -O3 -fno-fast-math @numeric -shared -static -static-libstdc++ -static-libgcc '-Wl,--no-insert-timestamp' -o "$target.dll" "$target.cpp"
        if ($LASTEXITCODE) {throw "Build failed: $target"}
    }
} finally {Pop-Location}
