# Talk to the board over the USB-C console at COM12, one session, one command at a time.
#
#   .\ser.ps1 -Cmd @("ip -br addr", "ls /etc/netplan")
#
# The USB-C gadget is a plain 115200 8N1 login console (doc-cerik/06, 故障对照 §1). Everything
# goes through a shell prompt, so nothing here depends on the board speaking a protocol — which
# is the point when the only thing left working is a serial line.
#
# Two things about this gadget, both learned the hard way:
#   * Its output lags by up to a second and arrives in bursts, so a read that stops at the first
#     quiet moment returns the *previous* command's answer. Wait a fixed time and take whatever
#     has piled up.
#   * Opening and closing the port repeatedly leaves it wedged, so one call does every command.
param(
    [string]$Port = "COM12",
    [int]$Baud = 115200,
    [string[]]$Cmd,
    [string]$User = "user",
    [string]$Pass = "user",
    [int]$SettleMs = 2500,
    [switch]$Login,
    [switch]$ShowPrompt
)

$ErrorActionPreference = "Stop"

$sp = New-Object System.IO.Ports.SerialPort $Port, $Baud, "None", 8, "One"
$sp.DtrEnable = $true
$sp.RtsEnable = $true
$sp.ReadTimeout = 300
$sp.WriteTimeout = 5000

function Drain {
    param($sp, [int]$Ms)
    $sb = New-Object System.Text.StringBuilder
    $deadline = (Get-Date).AddMilliseconds($Ms)
    while ((Get-Date) -lt $deadline) {
        try { $chunk = $sp.ReadExisting() } catch { break }
        if ($chunk) { [void]$sb.Append($chunk) }
        Start-Sleep -Milliseconds 80
    }
    return $sb.ToString()
}

try {
    $sp.Open()
    Start-Sleep -Milliseconds 300
    [void](Drain $sp 400)

    $sp.Write("`n")
    $probe = Drain $sp 1200

    if ($probe -match "login:") {
        $sp.Write("$User`n")
        Start-Sleep -Milliseconds 800
        $sp.Write("$Pass`n")
        $probe = Drain $sp 2000
        if ($probe -match "Login incorrect") { throw "login failed for $User" }
        if ($probe -match "login:") { throw "still at a login prompt - check the password" }
    }

    if ($Login -and -not $Cmd) {
        $probe -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -Last 3
        return
    }

    # Clear whatever the previous session left half-typed: a stray quote leaves bash reading for
    # more input, and a command typed into that disappears with no output at all.
    foreach ($_ in 1..2) { $sp.Write([string][char]3); Start-Sleep -Milliseconds 150 }
    $sp.Write("`n")
    [void](Drain $sp 600)

    $n = 0
    foreach ($c in $Cmd) {
        $n++
        $sp.Write("$c`n")
        $out = Drain $sp $SettleMs
        Write-Output "===== [$n] $c"
        foreach ($l in ($out -split "`r?`n")) {
            if ($l.TrimEnd() -eq $c) { continue }
            if (-not $ShowPrompt -and $l -match "^\S+@\S+ \([^)]*\):\S*\$") { continue }
            if ($l.Trim().Length -eq 0) { continue }
            Write-Output $l
        }
    }
}
finally {
    if ($sp.IsOpen) { $sp.Close() }
    $sp.Dispose()
}
