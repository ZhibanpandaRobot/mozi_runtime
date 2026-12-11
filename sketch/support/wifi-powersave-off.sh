#!/bin/bash
set -euo pipefail
# Turn Wi-Fi power saving off for every Wi-Fi connection, now and after every reconnect or reboot.
# With power saving the radio sleeps between beacons; on an ath10k 5 GHz link the web page saw
# ~1 s link outages and 8% ping loss, which expired the web calibration lease.
# NetworkManager applies the global default to every connection whose own powersave is "default" (0);
# a connection that sets powersave explicitly is switched to "default" so the global value wins.
#   install:   sudo bash sketch/support/wifi-powersave-off.sh
#   uninstall: sudo bash sketch/support/wifi-powersave-off.sh --uninstall   (back to the NetworkManager default)
# Applying the change reconnects Wi-Fi once (a few seconds): run it from a wired/serial console, or expect an SSH
# session over Wi-Fi to drop and log in again.
conf=/etc/NetworkManager/conf.d/90-mozi-wifi-powersave-off.conf
command -v nmcli >/dev/null || { echo "NetworkManager (nmcli) not found; nothing to do" >&2; exit 1; }

if [ "${1:-}" = "--uninstall" ]; then
  rm -f "$conf"
  nmcli general reload conf
  echo "Removed $conf; Wi-Fi power saving follows the NetworkManager default after the next reconnect"
  exit 0
fi

cat > "$conf" <<'EOF'
# mozi: Wi-Fi power saving off (2 = disable) for every connection; see sketch/support/wifi-powersave-off.sh
[connection]
wifi.powersave = 2
EOF
nmcli general reload conf
active=()
while IFS=: read -r name type; do
  [ "$type" = "802-11-wireless" ] || continue
  if [ "$(nmcli -g 802-11-wireless.powersave connection show "$name")" != "0 (default)" ]; then
    nmcli connection modify "$name" 802-11-wireless.powersave 0
  fi
done < <(nmcli -t -f NAME,TYPE connection show)
while IFS=: read -r name type; do
  [ "$type" = "802-11-wireless" ] && active+=("$name")
done < <(nmcli -t -f NAME,TYPE connection show --active)
echo "Wrote $conf"
# Power saving is set when a connection is activated: reconnect the active Wi-Fi once, detached from this shell
# so it finishes even when the SSH session runs over that Wi-Fi.
for name in "${active[@]}"; do
  echo "Reconnecting '$name' to apply it (an SSH session over Wi-Fi drops for a few seconds)"
  setsid nohup nmcli connection up "$name" >/dev/null 2>&1 < /dev/null &
done
