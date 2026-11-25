# Lapilli on V100: Docker image and setup guide

This repository shares a Docker image of [Lapilli](https://github.com/chris83-dev/lapilli-v100), the NVIDIA V100
port of the [Basalt](https://github.com/jesdga95/basalt) inference engine. It is set up to serve Qwen3.8-Flash-Next
(abliterated, IQ4_XS, 91 GB). The model file is not part of it.

[SETUP.md](SETUP.md) is the guide. It was written for a server with three V100s of different sizes (one SXM2 32 GB,
one SXM2 16 GB, one PCIe 16 GB) running Ubuntu 26.04, with a system disk of about 20 GB and a large storage pool
mounted at `/modelweights`. It also says what has been tested and what has not.

## Get the bundle

The image archive is 2.4 GB, and a file in a GitHub release has to stay under 2 GiB. The release therefore holds the
bundle in two parts.

1. From the [latest release](https://github.com/Csavoldi/lapilli-v100-share/releases/latest), download
   `lapilli-v100-bundle.tar.gz.part00` and `lapilli-v100-bundle.tar.gz.part01`.
2. Join them: `cat lapilli-v100-bundle.tar.gz.part* > lapilli-v100-bundle.tar.gz`
3. Compare `sha256sum lapilli-v100-bundle.tar.gz` with the checksum in the release notes.
4. Unpack it: `tar xzf lapilli-v100-bundle.tar.gz`
5. Go into the folder and follow [SETUP.md](SETUP.md) from step 1: `cd lapilli-v100`

With the GitHub CLI installed, step 1 is one command:

```bash
gh release download --repo Csavoldi/lapilli-v100-share --pattern 'lapilli-v100-bundle.tar.gz.part*'
```

The unpacked folder holds the guide as `README.md`, with `compose.yaml`, `.env.example`, `Dockerfile`, `load.sh` and
`SHA256SUMS` beside the image archive.

## About the image

The engine was built for compute capability 7.0, which is the V100, and is not meant for other GPU generations.
Lapilli is MIT licensed, and the image carries its license and the notices of Basalt, Strata, llama.cpp and the rest
in `/opt/lapilli/`.
