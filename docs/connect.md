# Connect to the GPU box

One RTX 4090 (48 GB VRAM, 100 GB disk) on Vast.ai, NLP Course workspace. It costs **$0.713/hour** from the shared course credit while it exists.

## 1. Connect (Windows PowerShell)

Your SSH key must already be on the instance.

```powershell
ssh -p 5092 root@69.176.92.107
```

Type `yes` the first time. If it does not connect, use the proxy:

```powershell
ssh -p 18011 root@ssh6.vast.ai
```

New laptop or no key? Create one and send the copied line to Oleksii. Send only the `.pub` key.

```powershell
ssh-keygen -t ed25519
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub" | Set-Clipboard
```

## 2. Work inside tmux

Jobs in tmux keep running if your laptop disconnects.

```bash
tmux new -A -s train
```

Detach with `Ctrl+B`, then `D`. Run the same command to come back.

## 3. Check before you start a job

We share one GPU and one root user.

```bash
nvidia-smi
tmux ls
```

If someone's job is running, do not start another one without asking.

## 4. Hugging Face

Use your own token, with access to the `vibers-union` organization. Do not save it in the repo.

```bash
export HF_TOKEN=your_token
```

Dataset (private): [`vibers-union/tofu-uk`](https://huggingface.co/datasets/vibers-union/tofu-uk)

## 5. Where things are

| Path | What |
|---|---|
| `/root/English-Ukrainian-Unlearning` | copy of our repo (no `.git`, may be behind GitHub) |
| `/root/open-unlearning` | open-unlearning with our configs |
| `/venv/main` | Python environment, active after SSH login |

Experiment commands: [`training/README.md`](../training/README.md). Review the code first and change the plan if needed. The setup is **not verified yet**: the last test run failed on a torchvision mismatch, and the fix is untested.

## 6. Before you finish

- Upload results and checkpoints to `vibers-union`. **Destroy deletes everything on the box.**
- If nobody needs the box, destroy it: Vast console → **NLP Course** → **Instances** → trash icon.
- **Stop** is not enough, because a stopped box still charges for disk.
