#!/usr/bin/env bash
# Interactive Runpod entrypoint. Training starts only when explicitly requested.
set -euo pipefail
umask 077
mkdir -p /root/.ssh /run/sshd /workspace
public_key=${PUBLIC_KEY:-${SSH_PUBLIC_KEY:-}}
if [[ -n "$public_key" ]]; then
    key_file=$(mktemp)
    printf '%s\n' "$public_key" > "$key_file"
    ssh-keygen -lf "$key_file" >/dev/null
    touch /root/.ssh/authorized_keys
    awk '!seen[$0]++' /root/.ssh/authorized_keys "$key_file" > /root/.ssh/authorized_keys.new
    mv /root/.ssh/authorized_keys.new /root/.ssh/authorized_keys
    rm "$key_file"
fi
if [[ ! -s /root/.ssh/authorized_keys ]]; then
    echo 'Set PUBLIC_KEY to your SSH public key before starting this interactive Pod.' >&2
    exit 1
fi
chmod 700 /root/.ssh
chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A
exec /usr/sbin/sshd -D -e \
    -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no \
    -o PermitRootLogin=prohibit-password
