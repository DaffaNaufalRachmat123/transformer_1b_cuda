#!/bin/sh
# Stream an allowlist; the container receives no host mounts.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
binary="$here/../artifacts/63050345/grad_check"
image=${WRAPPER_CC_IMAGE:-gcc:13-bookworm}
COPYFILE_DISABLE=1 tar -cf - -C "$(dirname "$binary")" grad_check -C "$here" cpu.c exports.map |
docker run -i --rm --platform linux/amd64 --network none --read-only \
  --cap-drop ALL --security-opt no-new-privileges --user 65534:65534 \
  --memory 512m --pids-limit 64 --tmpfs /tmp:rw,exec,size=64m \
  "$image" sh -eu -c '
    cd /tmp
    tar xf - grad_check cpu.c exports.map
    echo "28f017d222bcf43c44dd2b1d93a23bf6b895cc8c307125b7e5aeb4dd39396080  grad_check" | sha256sum -c -
    gcc -std=gnu11 -O2 -Wall -Wextra -Werror -shared -fPIC cpu.c \
      -Wl,-soname,libcudart.so.12,--version-script=exports.map -lm -o libcudart.so.12
    export LD_LIBRARY_PATH=/tmp
    ./grad_check
    rc=0; WRAPPER_TEST_BAD_ROPE=1 ./grad_check > negative.log || rc=$?
    test "$rc" = 1 && grep -F "R^T(R(v))" negative.log | grep -F "FAIL" && grep -F "1 CHECK(S) FAILED" negative.log || exit 2
    echo "Negative control detected: wrong inverse rotation"
  '
