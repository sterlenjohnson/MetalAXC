# OpenWrt side (UNTESTED: no router was available when this was written)

The MacBook does the inference; the router only gives it a stable address and keeps
the port off the WAN. Nothing here is required if you rely on the laptop firewall.

1. Reserve a DHCP lease so clients and the firewalld subnet rule stay valid:

```sh
# on the router; MAC and IP are placeholders
uci add dhcp host
uci set dhcp.@host[-1].name='mbp-llama'
uci set dhcp.@host[-1].mac='AA:BB:CC:DD:EE:FF'
uci set dhcp.@host[-1].ip='192.168.1.50'
uci commit dhcp && /etc/init.d/dnsmasq restart
```

2. Do NOT add a port-forward / DNAT rule from wan. The default OpenWrt `wan` zone
   rejects inbound, which is what we want. Verify none exists:

```sh
uci show firewall | grep -i -B2 -A6 'dest_port.*8080'   # expect no wan->lan redirect
```

3. Optional explicit belt-and-braces: reject WAN traffic to the host/port.

```sh
uci add firewall rule
uci set firewall.@rule[-1].name='Block-WAN-llama'
uci set firewall.@rule[-1].src='wan'
uci set firewall.@rule[-1].dest='lan'
uci set firewall.@rule[-1].dest_ip='192.168.1.50'
uci set firewall.@rule[-1].dest_port='8080'
uci set firewall.@rule[-1].proto='tcp'
uci set firewall.@rule[-1].target='REJECT'
uci commit firewall && /etc/init.d/firewall restart
```

4. Optional: `uci set dhcp.@dnsmasq[0].local='/lan/'` and a `dhcp.@domain` entry giving
   `llama.lan` -> 192.168.1.50 for clients that lack mDNS.

Remote access from outside the LAN: use WireGuard to the router, not a port-forward.
