#!/usr/bin/env bash
# Real container startup, authenticated SSH and restart checks on the CPU CI host.
set -euo pipefail
image=$1
test_dir=$(mktemp -d)
container=
cleanup() {
    if [[ -n "$container" ]]; then docker rm -f "$container" >/dev/null; fi
    rm -rf "$test_dir"
}
trap cleanup EXIT
ssh-keygen -q -t ed25519 -N '' -f "$test_dir/key"
container=$(docker run -d -e PUBLIC_KEY="$(cat "$test_dir/key.pub")" -p 127.0.0.1::22 "$image")
check_connection() {
    local port
    port=$(docker port "$container" 22/tcp | cut -d: -f2)
    for attempt in {1..30}; do
        if ssh -i "$test_dir/key" -p "$port" -o BatchMode=yes -o IdentitiesOnly=yes \
            -o ConnectTimeout=2 -o StrictHostKeyChecking=accept-new \
            -o UserKnownHostsFile="$test_dir/known_hosts" root@127.0.0.1 "$1"; then
            return 0
        fi
        sleep 1
    done
    docker logs "$container"
    return 1
}
check_connection 'test -s /opt/QoreRL/.source-revision && /opt/qorerl/envs/learner/bin/python --version && /opt/qorerl/envs/rollout/bin/python --version && touch /workspace/ssh-restart-check'
docker restart "$container" >/dev/null
check_connection 'test -f /workspace/ssh-restart-check'
echo 'SSH startup and same-container restart passed; Runpod connectivity remains untested.'
