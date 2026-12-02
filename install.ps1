# SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser
# install.ps1: the hakm engine on Windows, from the latest GitHub release.
#
#   irm https://raw.githubusercontent.com/mithraeums/hako/main/install.ps1 | iex
#
# Puts hakm.exe in %USERPROFILE%\.hako\bin, where hako looks for it, and adds that
# folder to your user PATH so `hakm` works in a new terminal. It tries the
# x86-64-v3 build first (AVX2 and FMA, most CPUs since 2013): that build exits 1
# on a CPU without them, and then the baseline build goes in instead. Each build
# is checked against its .sha256 before it is installed.
#   $env:HAKM_REPO    another repo (default mithraeums/hako)
#   $env:HAKM_BASE    a URL holding the zips and .sha256 files, instead of the
#                     latest release (to try a build before it is released)
#   $env:HAKM_NOPATH  1 leaves PATH alone
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # the progress bar makes downloads crawl in PowerShell 5
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$repo = if ($env:HAKM_REPO) { $env:HAKM_REPO } else { 'mithraeums/hako' }
$root = if ($env:HOME) { $env:HOME } else { $env:USERPROFILE }
$bin = Join-Path $root '.hako\bin'
$tmp = Join-Path ([IO.Path]::GetTempPath()) ('hakm-' + [guid]::NewGuid())
New-Item -ItemType Directory -Force $bin, $tmp | Out-Null

try {
	$base = $env:HAKM_BASE
	if (-not $base) {
		Write-Host "fetching the latest release of $repo..."
		$tag = (Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest").tag_name
		if (-not $tag) { throw 'could not resolve the latest release (rate-limited?)' }
		Write-Host "latest: $tag"
		$base = "https://github.com/$repo/releases/download/$tag"
	}

	function Get-Build([string]$name) {
		$zip = Join-Path $tmp "$name.zip"
		$sha = Join-Path $tmp "$name.sha256"
		Invoke-WebRequest "$base/$name.zip" -OutFile $zip -UseBasicParsing
		Invoke-WebRequest "$base/$name.sha256" -OutFile $sha -UseBasicParsing
		Expand-Archive $zip -DestinationPath $tmp -Force
		$exe = Join-Path $tmp "$name\hakm.exe"
		$want = ((Get-Content $sha -Raw).Trim() -split '\s+')[0].ToLower()
		$got = (Get-FileHash $exe -Algorithm SHA256).Hash.ToLower()
		if ($got -ne $want) { throw "sha256 verify FAILED for $name" }
		return $exe
	}

	$exe = Get-Build 'hakm-windows-x86_64-v3'
	# Start-Process, not &: PowerShell 5 under 'Stop' turns a native program's
	# stderr into a terminating error, and the v3 build's refusal is on stderr
	$p = Start-Process -FilePath $exe -ArgumentList '--version' -Wait -PassThru -NoNewWindow `
		-RedirectStandardOutput (Join-Path $tmp 'out.txt') -RedirectStandardError (Join-Path $tmp 'err.txt')
	if ($p.ExitCode -eq 0) {
		Write-Host 'this CPU has AVX2 and FMA: the faster x86-64-v3 build'
	} else {
		Write-Host 'this CPU lacks AVX2 or FMA: the baseline build'
		$exe = Get-Build 'hakm-windows-x86_64'
	}
	Write-Host 'sha256 ok.'

	$dest = Join-Path $bin 'hakm.exe'
	try { Copy-Item $exe $dest -Force }
	catch { throw "could not replace $dest (is hako running? it keeps hakm.exe open): quit it and run this again" }

	if ($env:HAKM_NOPATH -ne '1') {
		$path = [Environment]::GetEnvironmentVariable('Path', 'User')
		if (-not (($path -split ';') -contains $bin)) {
			$new = if ($path) { $path.TrimEnd(';') + ";$bin" } else { $bin }
			[Environment]::SetEnvironmentVariable('Path', $new, 'User')
			Write-Host "added $bin to your user PATH (new terminals see it)"
		}
		if (-not (($env:Path -split ';') -contains $bin)) { $env:Path = "$env:Path;$bin" }
	}

	& $dest --version
	Write-Host 'installed. next: hakm pull hako-sho'
}
finally {
	Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
