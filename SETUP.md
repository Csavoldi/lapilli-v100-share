# Lapilli on V100: Qwen3.8-Flash-Next abliterated server in Docker

This bundle runs [Lapilli](https://github.com/chris83-dev/lapilli-v100), the NVIDIA V100 port of the
[Basalt](https://github.com/jesdga95/basalt) inference engine, in Docker. It serves Qwen3.8-Flash-Next (abliterated,
IQ4_XS, 91 GB) through an OpenAI-compatible API, an Anthropic-compatible API and a chat web page. The engine is built
for compute capability 7.0, which is the V100, and is not meant for other GPU generations.

The steps were written for a server with three V100s of different sizes (one SXM2 32 GB, one SXM2 16 GB, one PCIe
16 GB) running Ubuntu 26.04, with a system disk of about 20 GB and a large storage pool mounted at `/modelweights`.
The same steps work on other V100 machines once the paths, the card numbers and the package names match.

The whole setup is seven steps: install the 580 driver and Docker, move Docker's storage to the pool, add the NVIDIA
Container Toolkit, run `./load.sh`, put the model file in the pool, set `GPUS` in `.env` with the 32 GB card first,
and start with `docker compose up -d`.

## Files in the bundle

| File | What it is |
| --- | --- |
| `lapilli-v100_7588701-cuda12.9-runtime.tar.zst` | the image `lapilli-v100:7588701-cuda12.9-runtime` (linux/amd64), 2.4 GB |
| `SHA256SUMS` | checksums of the other files |
| `load.sh` | checks the bundle against `SHA256SUMS`, then loads the image into Docker |
| `compose.yaml` | the server: port, GPUs, model file, engine flags |
| `.env.example` | copy to `.env`; holds the GPU order, the port, the model directory and the model file |
| `Dockerfile` | how the runtime image was derived from the full build image (nothing is compiled) |
| `README.md` | this file |

Unpack the bundle into a folder of its own and run every command below from inside it; `.env` and `data/` are
created beside `compose.yaml`. The image carries `compose.yaml`, `README.md` and `Dockerfile` as well, in
`/opt/lapilli/share/`. The model file is in neither; step 5 gets it.

## What the server needs

- One or more NVIDIA V100 cards. With three of different sizes the 32 GB card goes first (step 6).
- An NVIDIA driver of the 580 series, which step 1 installs. NVIDIA's
  [deprecation schedule for Unix drivers](https://forums.developer.nvidia.com/t/unix-graphics-feature-deprecation-schedule/60588)
  names the 580 series as the last one for Volta, so a driver from a newer series will not run a V100.
- Docker Engine with Compose 2.30 or later, which understands the `gpus:` setting, and the NVIDIA Container Toolkit,
  so that `docker run --gpus all ...` works.
- About 32 GB of RAM for the experts that do not fit in VRAM, besides room for the file cache.
- 91 GB for the model, on storage that reads at 300 MB/s or better, and up to 7 GB for the image. On a server with a
  20 GB system disk both go on the second pool (step 2).

## 1. Install the driver and Docker

The package names are the ones in the archive of Ubuntu 26.04.

```bash
sudo apt update
sudo apt install -y nvidia-driver-580-server
sudo reboot
nvidia-smi --query-gpu=index,name,memory.total --format=csv
```

`nvidia-smi` has to list every V100. Its header shows the driver version, which starts with 580, and
`CUDA Version: 12.9` or later. Should Ubuntu's driver tool offer a newer series, stay on 580.

Then Docker:

```bash
sudo apt install -y docker.io docker-compose-v2 zstd
sudo usermod -aG docker "$USER"
```

Log out and back in for the group to apply, or run the remaining steps as root.

## 2. Move Docker's storage to the pool

Docker unpacks its images under `/var/lib/docker` on the system disk. This image takes about 4 GB there, and about
7 GB on Docker 29 and later, which also keep the compressed layers. On a 20 GB system disk that is a large share of
what is free, so point Docker at the pool:

```bash
sudo mkdir -p /modelweights/docker
sudo tee /etc/docker/daemon.json >/dev/null <<'EOF'
{ "data-root": "/modelweights/docker" }
EOF
sudo systemctl restart docker
docker info -f 'Docker data root: {{.DockerRootDir}}'
```

The last line should print `/modelweights/docker`. If `/etc/docker/daemon.json` exists already, add the `data-root`
key to it instead of replacing the file. If Docker already holds images or containers in `/var/lib/docker`, copy them
over first (`sudo rsync -a /var/lib/docker/ /modelweights/docker/`) or Docker will no longer find them. The pool has
to be mounted before Docker starts; after a reboot, `findmnt /modelweights` shows whether it is.

## 3. Add the NVIDIA Container Toolkit

The toolkit is not in Ubuntu's archive. Follow the apt part of NVIDIA's
[install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then
register it with Docker:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.9.1-base-ubuntu24.04 nvidia-smi
```

`nvidia-ctk` adds its settings to `/etc/docker/daemon.json` and leaves the `data-root` line from step 2 alone. The
last command should print the card list from inside a container.

## 4. Load the image

```bash
chmod +x load.sh
./load.sh
```

`zstd` unpacks the archive; step 1 installed it. If the download dropped the executable bit, the `chmod` line puts
it back, and `bash load.sh` works without it. By hand, `load.sh` does this:

```bash
sha256sum --check SHA256SUMS
zstd --decompress --stdout lapilli-v100_7588701-cuda12.9-runtime.tar.zst | docker load
```

Afterwards `docker images lapilli-v100` lists `lapilli-v100   7588701-cuda12.9-runtime`.

## 5. Get the model

The image serves one model file, and the file is not part of the bundle. The default settings expect
`Qwen3.8-FN-Huihui-v2-UD-IQ4_XS.basalt` (Qwen3.8-Flash-Next, abliterated, IQ4_XS, 91 GB) in `/modelweights`, so ask
whoever gave you the image for a copy. A complete file is 97,657,929,523 bytes long (`stat -c %s FILE`). It is not
compressed, so a plain copy is as quick as it gets, and `rsync` resumes:

```bash
rsync -av --info=progress2 FILE.basalt <user>@<server>:/modelweights/
```

To confirm a copy byte for byte, run `sha256sum FILE` on both machines and compare the two lines.

The official packs work too. They are public at
[jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt), and none of them is
abliterated. `Qwen3.8-FN-UD-IQ4_XS.basalt` is the IQ4_XS quant of the original model:

```bash
sudo curl -L -C - -o /modelweights/Qwen3.8-FN-UD-IQ4_XS.basalt \
  https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/main/Qwen3.8-FN-UD-IQ4_XS.basalt
```

It is 97,645,345,884 bytes long, and the repository lists the sha256
`e277c4326319f578b4095aecef2eb3c18efa58e01d7249af63570835ba8a9850` for it. If the download breaks off, the same
command continues where it stopped. Then set two lines in `.env` (next step):

```
MODEL=Qwen3.8-FN-UD-IQ4_XS.basalt
ALIAS=qwen3.8-flash-next-ud-iq4_xs
```

## 6. Put the 32 GB card first

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv
cp .env.example .env
nano .env
```

The engine gives the dense weights and the KV cache to the first card in `GPUS` and lets every card after it hold
experts, filling whatever VRAM it has. So the 32 GB card goes first. If `nvidia-smi` numbers it 0 and the two 16 GB
cards 1 and 2, the default `GPUS=0,1,2` is right; otherwise reorder the numbers, as in `GPUS=2,0,1`.

`.env` also holds `PORT` (8185), `MODELS_DIR` (`/modelweights`), `MODEL`, `ALIAS` and the `PEER_P2P` switch described
under "Settings you may want to change".

## 7. Start the server

```bash
mkdir -p data
docker compose up -d
docker compose logs -f
```

The engine reads the whole 91 GB file at start, five minutes or so on storage that reads at 300 MB/s. It is ready at
the line `[server] weights  loaded, ctx=524288 images=on`; Ctrl+C only ends the log view. The chat page is at
`http://<server>:8185/` and the API at `http://<server>:8185/v1`:

```bash
curl http://127.0.0.1:8185/v1/models

curl http://127.0.0.1:8185/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-flash-next-unsloth-ud-iq4_xs",
  "messages": [{"role": "user", "content": "Count from 1 to 5."}],
  "max_tokens": 64}'
```

`docker compose down` stops it. The engine's own log is in `data/.cache/basalt/<id>/engine.log`.

The server has no API key and listens on every interface of the machine. Anyone who can reach the port can use the
model. To keep it on the machine itself, put `PORT=127.0.0.1:8185` in `.env`. To require a key, add `--api-key` and
the key as the last two items of `command:` in `compose.yaml`. The key then sits in the file in plain text, so mind
who can read that file.

### Without Compose

```bash
docker run -d --name lapilli --restart unless-stopped --gpus all --ipc host --ulimit memlock=-1 \
  -p 8185:8080 -v /modelweights:/models:ro -v "$PWD/data:/data" \
  lapilli-v100:7588701-cuda12.9-runtime
```

The image's default command is the one in `compose.yaml`, with `--gpu 0,1,2`. To change it, give the whole command
after the image name.

## How the three cards are used

Lapilli puts the dense weights, the KV cache and its own expert cache on the first card. Each later card is an
expert tier: it holds experts and computes them. Experts that fit nowhere in VRAM are served from RAM. Cards that
differ in memory size always work this way, since the engine considers another arrangement only for cards that
match. With three cards of different sizes it also reads long prompts on the main card alone.

The start of the engine log should name the 32 GB card as `main` and the other two as `expert tier`, followed by a
`plan` line for each place (`cuda0`, `cuda1`, `cuda2`, `ram`) with the bytes it gets. By the engine's rules the split
should come out near 30 GiB on the 32 GB card, 14 to 15 GiB on each 16 GB card and 32 GiB in RAM: about two thirds
of the 91 GB file in VRAM, the rest read from RAM as it is needed. With `--max-context 524288` and `--kv int8`, the
KV cache takes up to 7.8 GiB on the main card.

This layout has not been run yet. It follows from the engine's documented rules, and the engine runs up to three
expert tiers. Lapilli's author has tested one machine only, with two V100-SXM2 32 GB under Windows, and lists a
single V100, 16 GB and PCIe cards, Linux, NVLink with peer access on and packs other than `UD-Q4_K_XL` as not
tested. The first start on a machine like this is a test: read the `gpus:` and `plan` lines, then the "If it does
not start" table if the load fails.

Long prompts take time. The E5-2673 v4 has no AVX-512, and the engine prints a warning about that on every start.
`--prefill-cpu-share` (0.6 by default) sets how much of each prompt the CPUs compute; a lower value moves work to
the GPUs.

## Log lines that are normal

These lines belong to a V100 start. None of them is a fault:

| Line | Meaning |
| --- | --- |
| `[server] warning  no api key, open to the network (--api-key KEY)` | No key is set (see step 7). |
| `[server] warning: this CPU has no AVX-512: ...` | The CPUs compute their share of each prompt on AVX-2. |
| `[server] warning: mid_chain: device not covered ...` and `[server] warning: fallback: GDN qkv + z without dense_tc_pair ...` | Kernel choices for V100. |
| `[server] video    off, no FFmpeg libraries found ...` | Video input is off; images work. Video needs FFmpeg libraries in the container, and the image has none. |

## Settings you may want to change

`GPUS`, `MODEL`, `ALIAS` and `PEER_P2P` are set in `.env`. The rest are items of `command:` in `compose.yaml`.

| To | Change |
| --- | --- |
| Use fewer cards | `GPUS`, for example `GPUS=0` for the 32 GB card alone (a single V100 is on the author's untested list) |
| Free VRAM for experts | `--max-context`: 262144 halves the KV cache, which can grow to 7.8 GiB on the main card |
| Leave more room on the main card | `--vram-reserve-mib`: 700 by default, 256 at the least |
| Leave more room on the other cards | `--peer-reserve-mib`: 600 by default. Raise it if the start prints `prefill peer: the peer's buffers do not fit` |
| Let the CPUs do less of each prompt | `--prefill-cpu-share`: 0.6 by default, a share between 0 and 1 |
| Direct copies between GPUs | `PEER_P2P=1` (see below) |

Peer-to-peer copies are off by default here. The author of the V100 port found that direct copies between two V100s
returned wrong data, so the engine keeps them off unless `BASALT_PEER_NO_P2P=0` asks for them. `PEER_P2P=1` in `.env`
passes that value along. On a machine nobody has tested, off is the setting to start with.

## If it does not start

`docker compose logs` has the reason. The usual ones:

| Line in the log | Cause |
| --- | --- |
| `[server] error: ...` with `does not fit` or `out of memory` | A card or the RAM had less room than the engine planned for. Another program is using a GPU (`nvidia-smi`), or the 32 GB card is not first in `GPUS`. |
| `basalt serve: error: cannot open /models/...` | `MODEL` in `.env` names a file that is not in the models directory. `ls /modelweights` shows what is there. |
| `CUDA driver version is insufficient` | The driver is older than 575, too old for CUDA 12.9. |
| `could not select device driver "" with capabilities: [[gpu]]` | The NVIDIA Container Toolkit is missing or not registered with Docker: step 3. |
| `no space left on device` while loading | Step 2 was skipped. |
| The `gpus:` line names the wrong card as `main` | Fix `GPUS` in `.env` and run `docker compose up -d` again. |

To see what the engine will do with the cards before loading 91 GB:

```bash
docker run --rm --gpus all --entrypoint /opt/lapilli/bin/basalt \
  lapilli-v100:7588701-cuda12.9-runtime --gpu-plan --gpu 0,1,2
```

It prints the cards the engine would use as one JSON line and exits. Run it while no model is loaded: it takes a
little VRAM on each card for a moment.

## About this image

- `lapilli-v100:7588701-cuda12.9-runtime` holds the engine (`basalt`, `basalt-vision`, `basalt-bench`,
  `basalt-probe`), the Python server and its environment exactly as they are in the build image
  `lapilli-v100:7588701-cuda12.9` (Lapilli commit `7588701`, built for compute capability 7.0), on the CUDA 12.9
  runtime base `nvidia/cuda:12.9.1-runtime-ubuntu24.04`. The build image's compiler toolchain, build tree and an
  unrelated Strata tree are left out, which is why it is 4.0 GB of files against about 15 GB.
- The build image is not published. `Dockerfile` records how the runtime image was derived, and it rebuilds the
  runtime image only on a machine that has the build image in its Docker store.
- The runtime image was compared with the build image. The 3,181 files under `bin/`, `serve/`, `tools/`, `data/`,
  `.venv/` and `docs/` are byte for byte the same, none of the 52 shared objects lacks a library, the server gives
  the same answers from both without a GPU (`--mock-engine`), and `--gpu-plan` prints the same from both on a V100.
- It has not been run with the real model yet. The engine files are unchanged from the build image, which serves
  this model with the flags in `compose.yaml`. The first `docker compose up` on a new machine is the test of the
  slim image and of the card layout, so send a message through the chat page before relying on it.
- Lapilli is MIT licensed (`/opt/lapilli/LICENSE`, with the notices of Basalt, Strata, llama.cpp and the rest in
  `/opt/lapilli/THIRD_PARTY_LICENSES`). Upstream: <https://github.com/chris83-dev/lapilli-v100>.
