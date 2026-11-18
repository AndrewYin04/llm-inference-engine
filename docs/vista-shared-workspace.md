# Vista shared workspace and GPU access

The team has a persistent shared directory on TACC Stockyard. A GPU compute node is requested separately through Slurm; this setup does not reserve a permanent node or give everyone access to another user's running job.

## Shared location

| Setting | Value |
| --- | --- |
| System | Vista: `vista.tacc.utexas.edu` |
| Project charge code | `TRA25006` |
| Unix group | `G-828326` |
| Directory owner | `tud` (Tu Duong) |
| Shared directory | `/work/11856/tud/379k-transformers` |
| Intended subdirectories | `models/`, `inputs/`, `results/`, `docs/` |

Access is granted to the Unix group, which may include other members of the course allocation beyond our four-person team. Every collaborator needs their own TACC account, Vista allocation access, and membership in `G-828326`.

## Access from your own account

From your laptop, replace `YOUR_TACC_USERNAME` with your TACC username:

```sh
ssh YOUR_TACC_USERNAME@vista.tacc.utexas.edu
```

Complete TACC authentication, then run on the Vista login node:

```sh
groups
export TEAM_DIR=/work/11856/tud/379k-transformers
ls -ld "$TEAM_DIR"
ls "$TEAM_DIR"
```

Check that `groups` includes `G-828326`. Use the absolute path above: your own `$STOCKYARD` points to your personal directory, not Tu's shared workspace. Set `TEAM_DIR` again in new shells if needed.

To verify write access from a teammate's account:

```sh
touch "$TEAM_DIR/results/access-check-${USER}"
ls -l "$TEAM_DIR/results/access-check-${USER}"
```

If this succeeds, record it with the team. If it fails, send Tu the command, error, `groups` output, and `ls -ld` output. Group membership issues require the allocation manager or TACC support; changing directory permissions cannot add an account to the group.

## Where to put files

- `models/`: shared model files when available; the setup verification did not establish that any weights have been downloaded.
- `inputs/`: saved request traces and reference inputs.
- `results/`: experimental outputs; use a personal subdirectory and a distinct run name.
- `docs/`: supplementary shared notes. Keep maintained project documentation in Git.

For example:

```sh
mkdir -p "$TEAM_DIR/results/$USER"
```

Keep separate Git checkouts, build directories, and Python environments for each teammate under their own `$WORK`. Use Git to exchange code; a common mutable checkout can cause branch switches and builds to interfere. If you do not already have a personal checkout:

```sh
cd "$WORK"
git clone --branch feature/inference-baseline https://github.com/AndrewYin04/llm-inference-engine.git
```

The code branch above is the newer fixed-cache implementation branch. Tu's checkpoint demo is on `feature/tu-attention-checkpoint`; see [its instructions](checkpoint-attention-demo.md) for switching to that branch. Check with the team if these are later merged or replaced.

## Request a GPU session

Run this from a Vista login node using your own allocation access:

```sh
idev -A TRA25006 -p gh-dev -N 1 -n 1 -t 00:30:00
```

Wait until the interactive job starts and the prompt moves to a compute node. Then:

```sh
hostname
nvidia-smi
module load gcc cuda
export TEAM_DIR=/work/11856/tud/379k-transformers
ls "$TEAM_DIR"
```

Slurm chooses the node. The shared files are accessible from the compute node without being copied from a teammate's laptop. Do not assume a hostname from a previous session remains assigned to you. GPU runs require an allocated compute session; logging into Vista alone does not allocate a GPU.

From your personal checkout, build the current engine:

```sh
cd "$WORK/llm-inference-engine"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --parallel
```

See the [README](../README.md) for model preparation and inference, and [validation instructions](validation.md) for numerical and sanitizer checks. Storage setup does not establish CUDA compilation or model correctness. When finished with the interactive compute session, run `exit` to return to the login node.

## Verified permissions and remaining checks

On November 10, 2026, Tu supplied the following Vista output:

```text
drwx--x---+ 7 tud G-828326 4096 Nov 10 13:50 /work/11856/tud
drwxrws---+ 6 tud G-828326 4096 Nov 10 13:57 /work/11856/tud/379k-transformers
```

The shared directory's ACL was:

```text
user::rwx
group::rwx
other::---
default:user::rwx
default:group::rwx
default:mask::rwx
default:other::---
```

The parent permits group traversal. The shared directory allows owner/group access and uses setgid so newly created children inherit `G-828326`. The default ACL grants collaborative permissions to normally created children; applications that explicitly create private files can still restrict access. Existing files are not changed retroactively by a default ACL.

This verifies the owner's reported directory configuration. A successful access test from a second account and a successful GPU allocation were not supplied when this document was written. Teammates do not need to repeat the directory-creation or permission-setup commands.

## Official references

- [Sharing Project Files on TACC Systems](https://docs.tacc.utexas.edu/tutorials/sharingprojectfiles/)
- [TACC access control lists](https://docs.tacc.utexas.edu/tutorials/acls/)
- [Vista user guide](https://docs.tacc.utexas.edu/hpc/vista/)
