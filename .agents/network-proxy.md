# Workspace network proxy

Use the proxy service on this workstation's TCP port `8080` (username `p_atlas`)
when a command requires the authenticated enterprise network proxy. Keep the
actual password in ignored local configuration or hidden input; never write the
resolved password or authenticated proxy URL to tracked files, task records, or
logs.

## Select the proxy address

- **Local commands on this workstation**: use `127.0.0.1:8080`.
- **Remote hosts or containers**: use this workstation's reachable IPv4 address on
  the target's subnet. Containers have their own network namespace (`127.0.0.1`
  inside a container refers to the container itself).

## Windows PowerShell

Reuse the Git-ignored `.vaws-local/proxy.ps1` script in the same shell invocation
as subsequent network commands:

```powershell
. .\.vaws-local\proxy.ps1
# Or specify a verified workstation IPv4 address for remote access:
. .\.vaws-local\proxy.ps1 -ProxyHost '127.0.0.1'
```

Manual setup without `.vaws-local/proxy.ps1`:

```powershell
$proxyHostAddress = if ($env:PROXY_HOST) { $env:PROXY_HOST } else { '127.0.0.1' }
$proxySecret = Read-Host 'Proxy password (p_atlas)' -AsSecureString
$proxyPassword = [System.Net.NetworkCredential]::new('', $proxySecret).Password
$proxyEncodedPassword = [Uri]::EscapeDataString($proxyPassword)
$env:HTTPS_PROXY = "http://p_atlas:${proxyEncodedPassword}@${proxyHostAddress}:8080"
$env:HTTP_PROXY = $env:HTTPS_PROXY
$env:https_proxy = $env:HTTPS_PROXY
$env:http_proxy = $env:HTTP_PROXY
if ($env:NODE_OPTIONS -notmatch '(^|\s)--dns-result-order=') {
    $env:NODE_OPTIONS = ($env:NODE_OPTIONS + ' --dns-result-order=ipv4first').Trim()
}
Remove-Variable proxyPassword, proxyEncodedPassword, proxySecret
```

## Bash (Linux host or container)

When `.vaws-local/proxy.sh` is available, load it after setting `PROXY_HOST`:

```bash
export PROXY_HOST=VERIFIED_WORKSTATION_IP
source .vaws-local/proxy.sh
```

Manual setup in Bash:

```bash
set +x
export PROXY_HOST="${PROXY_HOST:-127.0.0.1}"
if [ -z "${VAWS_PROXY_PASSWORD:-}" ]; then
    read -r -s -p 'Proxy password (p_atlas): ' VAWS_PROXY_PASSWORD
    printf '\n'
fi
export VAWS_PROXY_PASSWORD
proxy_encoded_password="$(python3 -c 'import os, urllib.parse; print(urllib.parse.quote(os.environ["VAWS_PROXY_PASSWORD"], safe=""))')"
export HTTPS_PROXY="http://p_atlas:${proxy_encoded_password}@${PROXY_HOST}:8080"
export HTTP_PROXY="$HTTPS_PROXY"
export https_proxy="$HTTPS_PROXY" http_proxy="$HTTP_PROXY"
case " ${NODE_OPTIONS:-} " in
    *' --dns-result-order='*) ;;
    *) export NODE_OPTIONS="${NODE_OPTIONS:+$NODE_OPTIONS }--dns-result-order=ipv4first" ;;
esac
unset proxy_encoded_password
```
