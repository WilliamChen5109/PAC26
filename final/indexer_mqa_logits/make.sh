#!/usr/bin/env bash

# HPCKit's setvars.sh uses variables that may be unset while it initializes
# its component tables.  Do not enable `set -u` in this wrapper.
set +u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
set -e -o pipefail

usage() {
    cat <<EOF
用法: $(basename "$0") <gcc|bisheng> [setvars.sh路径]

  gcc       使用 GCC/g++ 编译
  bisheng   使用 Bisheng/clang++ 编译

也可以通过 HPCKIT_SET_VARS 环境变量指定 setvars.sh。未提供路径时，
默认使用 $HOME/HPCKit/latest/setvars.sh。
EOF
}

if [[ $# -lt 1 || $# -gt 2 ]]; then
    usage >&2
    exit 1
fi

compiler="$1"
setvars_path="${HPCKIT_SET_VARS:-${HPCKIT_ROOT:-$HOME/HPCKit/latest}/setvars.sh}"
if [[ $# -eq 2 ]]; then
    setvars_path="$2"
fi

if [[ ! -f "$setvars_path" ]]; then
    printf '错误: 找不到 HPCKit 环境脚本: %s\n' "$setvars_path" >&2
    printf '请通过第二个参数或 HPCKIT_SET_VARS 指定正确的 setvars.sh 路径。\n' >&2
    exit 1
fi

case "$compiler" in
    gcc)
        # 加载 HPCKit 时暂时关闭 errexit，避免其内部探测命令中断脚本。
        set +e
        source "$setvars_path" --use-gcc
        env_status=$?
        set -e
        (( env_status == 0 )) || exit "$env_status"
        g++ -O3 -march=armv9-a+sme+sve2+bf16 -fopenmp main.cpp -lkupl -o main
        ;;
    bisheng)
        # Bisheng 模式使用 clang++，并链接 compiler-rt/libunwind。
        # source 在未显式传参时会继承本脚本的 "$@"；清空它，避免
        # HPCKit 将 "bisheng" 误认为自己的未知选项。
        set +e
        set --
        source "$setvars_path"
        env_status=$?
        set -e
        (( env_status == 0 )) || exit "$env_status"
        clang++ -O3 -march=armv9-a+sme+sve2+bf16 -fopenmp \
            -rtlib=compiler-rt -unwindlib=libunwind main.cpp -o main
        ;;
    *)
        printf '错误: 不支持的编译器: %s\n\n' "$compiler" >&2
        usage >&2
        exit 1
        ;;
esac
