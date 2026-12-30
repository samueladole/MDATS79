# RAGScope — Deploying to an Azure VM

This guide puts RAGScope on one Azure virtual machine so that reviewers can use the dashboard from a browser. It runs the same Docker Compose stack as [installation.md, Option A](installation.md#option-a-docker), with the CPU models, and adds a front door that asks for a password and turns away floods of requests. You run every command yourself, so each step says what it does and why.

It assumes an Azure for Students subscription, but it works on any subscription.

## Contents

- [What you will build](#what-you-will-build)
- [What it costs](#what-it-costs)
- [1. Prepare your machine and subscription](#1-prepare-your-machine-and-subscription)
- [2. Create the VM](#2-create-the-vm)
- [3. Prepare the VM](#3-prepare-the-vm)
- [4. Deploy RAGScope](#4-deploy-ragscope)
- [5. Load the data](#5-load-the-data)
- [6. Check the deployment](#6-check-the-deployment)
- [7. Share it with reviewers](#7-share-it-with-reviewers)
- [8. Day-to-day operation](#8-day-to-day-operation)
- [Troubleshooting](#troubleshooting)
- [Next steps](#next-steps)

## What you will build

```text
 Browser ──HTTPS──▶ Caddy :443 ──▶ RAGScope dashboard :8501 ──▶ ChromaDB :8000
                    login,              │
                    rate limit          └──▶ Ollama :11434 (on the VM, not in Docker)

 Open to the internet: 80 and 443 (Caddy), and 22 (SSH) from your IP address only.
```

| Part | Where it runs | Role |
|---|---|---|
| Caddy | container, from [docker/caddy/](../docker/caddy/) | Gets a free HTTPS certificate, asks for a username and password, limits requests per IP address |
| RAGScope | container | The Streamlit dashboard and the RAG pipeline |
| ChromaDB | container | The vector store |
| Ollama | the VM itself, as a system service | Runs llama3.2:3b (answers) and qwen2.5:1.5b (scoring) |

[docker-compose.azure.yml](../docker-compose.azure.yml) adds Caddy to the normal [docker-compose.yml](../docker-compose.yml) and stops the dashboard and ChromaDB from publishing their ports, so Caddy is the only way in. The dashboard and ChromaDB have no login of their own.

What the protection covers:

- **The login** keeps out anyone without a username and password, bots included. Caddy checks it on every request, the dashboard's websocket included.
- **The rate limit** allows 300 requests a minute from one IP address, and answers anything over that with HTTP 429 and a `Retry-After` header. One dashboard page load makes about 25 requests, so a person never meets the limit. It also counts failed logins, which slows password guessing.
- **Ollama answers one request at a time** (`OLLAMA_NUM_PARALLEL=1`, set in step 3). If two reviewers ask questions at once, the second waits instead of both running out of memory.

The rate limit counts HTTP requests, and a dashboard query travels over the page's websocket. A logged-in user can therefore still queue up many queries. The login is the real barrier, so give logins only to people you trust.

## What it costs

The VM size this guide uses is `Standard_D4as_v7`: 4 vCPUs and 16 GB of memory. In [configuration.md's CPU tests](configuration.md#performance-on-a-cpu), 16 GB ran the CPU models without losing a score, while 8 GB only just fitted. Azure's list prices on 30 December 2026, UK South, Linux, pay-as-you-go, in US dollars:

| Item | Price | Billed |
|---|---|---|
| VM, `Standard_D4as_v7` | $0.211 an hour | Only while the VM runs |
| OS disk, 64 GB Standard SSD (E6) | $5.28 a month | All the time, even when the VM is off |
| Static public IP address | $0.005 an hour, about $3.65 a month | All the time |

Against the $100 Azure for Students credit:

| How you run it | About |
|---|---|
| On all the time | $5.40 a day: the credit lasts about 18 days |
| On for 2 hours a day | $22 a month |
| On all the time for a two-week review | $75 |
| Off (deallocated) | $9 a month for the disk and IP address |

So switch the VM off when nobody needs it. Prices change and differ by region: check yours in the [Azure pricing calculator](https://azure.microsoft.com/en-us/pricing/calculator/).

The free VM hours that Azure for Students includes (750 hours each of B1s, B2pts v2 and B2ats v2) do not help here: those sizes have 1 GB of memory, too little for the models.

Azure for Students needs no credit card, and Azure disables the subscription when the credit runs out or after 12 months, so you cannot run up a bill ([Azure for Students](https://azure.microsoft.com/en-us/free/students/), [program FAQ](https://learn.microsoft.com/en-us/azure/education-hub/azure-dev-tools-teaching/azure-students-program)). A disabled subscription also stops your VM, though, so watch the credit.

## 1. Prepare your machine and subscription

### Install the Azure CLI and log in

On your own computer, install the [Azure CLI](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli) (`az`), then:

```bash
az login                  # opens a browser to sign in
az account show -o table  # the subscription you are working in
```

If you have more than one subscription, pick the student one with `az account set --subscription "<name or id>"`.

### Check that you can create the VM

Azure limits how many vCPUs each subscription may run, per region and per VM family. Student subscriptions get small limits, and some families get none. Check before you start:

```bash
az vm list-usage --location uksouth -o table
```

Look at two rows:

- **Total Regional vCPUs** must have at least 4 free (limit minus current value).
- **Standard Dasv7 Family vCPUs** must also have at least 4 free. A limit of 0 means the family is closed to you.

If the Dasv7 family shows 0, pick another 4 vCPU, 16 GB size whose family has quota, for example `Standard_D4s_v6` (Dsv6 family, $0.233 an hour). Avoid the B-series for this: they are "burstable", and long model runs use up their CPU credits and slow to a crawl. To see what a region offers:

```bash
az vm list-skus --location uksouth --size Standard_D4 --resource-type virtualMachines \
  --query "[?restrictions==\`[]\`].name" -o tsv
```

This guide uses the `uksouth` (UK South) region. Any region works if your quota allows it there: change `uksouth` everywhere below.

### Set a budget alert

A budget emails you when spending reaches an amount you choose. It only warns; it does not stop anything.

1. In the [Azure portal](https://portal.azure.com), open **Cost Management + Billing**, then **Cost Management**, then **Budgets**.
2. Choose **Add**, keep the subscription as the scope, and set an amount, for example $20 a month.
3. Add alert conditions, for example at 50%, 80% and 100%, with your email address.

A new subscription can take up to 48 hours before budgets are available ([Microsoft's budget tutorial](https://learn.microsoft.com/en-us/azure/cost-management-billing/costs/tutorial-acm-create-budgets)). Your remaining credit is on the [Microsoft Azure Sponsorships](https://www.microsoftazuresponsorships.com/) page.

## 2. Create the VM

You can create the Azure resources in one of two ways. Both make the same things: a resource group, a network, a firewall, a public address with a DNS name, the VM, and a daily auto-shutdown.

- **[Option A: Terraform](#option-a-terraform)** describes them in files under [deploy/azure/](../deploy/azure/). One command creates them all, and another removes them all. Use it if you want to learn infrastructure as code.
- **[Option B: Azure CLI](#option-b-azure-cli)** creates them one command at a time, which shows what each piece does.

Either way, set these in your terminal; the commands in later steps use them:

```bash
RG=rg-ragscope
VM=ragscope-vm
```

### Option A: Terraform

Install [Terraform](https://developer.hashicorp.com/terraform/install) 1.9 or later. It signs in to Azure through the Azure CLI login from step 1.

You need an SSH key; if `~/.ssh/id_ed25519.pub` does not exist, create one with `ssh-keygen -t ed25519`. Then fill in your values:

```bash
cd deploy/azure
cp terraform.tfvars.example terraform.tfvars
az account show --query id -o tsv     # your subscription ID
curl -s https://api.ipify.org; echo   # your IP address: add /32 for ssh_allowed_cidr
nano terraform.tfvars
```

`dns_label` becomes part of the dashboard's address, `<dns_label>.uksouth.cloudapp.azure.com`, and must be unique in the region. [variables.tf](../deploy/azure/variables.tf) lists the optional settings and their defaults, such as `vm_size` and `auto_shutdown_time`. Git ignores `terraform.tfvars` and the state files Terraform writes.

```bash
terraform init      # downloads the Azure provider pinned in .terraform.lock.hcl
terraform plan      # shows what it will create; nothing changes yet
terraform apply     # creates it, after you type yes
terraform output    # the fqdn, IP address and SSH command
```

The `fqdn` output, something like `ragscope-ab.uksouth.cloudapp.azure.com`, is your dashboard's address. If your home IP address changes, update `ssh_allowed_cidr` and run `terraform apply` again.

Terraform records what it made in `terraform.tfstate` in this folder. Keep that file: Terraform needs it to change or remove the resources later. When you are finished, `terraform destroy` removes everything this option created.

Continue with [step 3](#3-prepare-the-vm).

### Option B: Azure CLI

Set two more values. The DNS label becomes part of the dashboard's address and must be unique in the region, so add something of your own:

```bash
LOCATION=uksouth
DNS_LABEL=ragscope-<your-initials-or-a-number>
```

**Resource group.** A resource group works like a folder. Everything goes in one, so you can delete it all with one command at the end:

```bash
az group create --name $RG --location $LOCATION
```

**The VM.** This creates an Ubuntu 24.04 VM, an SSH key on your computer if you have none (`~/.ssh/id_rsa`), a static public IP address with your DNS label, and a network security group (a firewall) that opens SSH:

```bash
az vm create \
  --resource-group $RG \
  --name $VM \
  --image Ubuntu2404 \
  --size Standard_D4as_v7 \
  --disk-controller-type NVMe \
  --os-disk-size-gb 64 \
  --storage-sku StandardSSD_LRS \
  --admin-username azureuser \
  --generate-ssh-keys \
  --public-ip-sku Standard \
  --public-ip-address-dns-name $DNS_LABEL \
  --nsg-rule SSH
```

`--disk-controller-type NVMe` is needed because the v6 and v7 sizes only attach disks over NVMe. The 64 GB disk holds Docker, the images, the models (about 3 GB) and the data; Ubuntu's default 30 GB is tight.

The output includes `publicIpAddress` and `fqdn`. The `fqdn`, something like `ragscope-ab.uksouth.cloudapp.azure.com`, is your dashboard's address. To see it again later:

```bash
az vm show -d -g $RG -n $VM --query "{ip:publicIps, fqdn:fqdns, state:powerState}" -o table
```

**Firewall rules.** `az vm create` made a security group named `${VM}NSG` with an SSH rule open to the whole internet. Narrow it to your own IP address, then open the web ports:

```bash
az network nsg rule list -g $RG --nsg-name ${VM}NSG -o table    # see the rule's name

MY_IP=$(curl -s https://api.ipify.org)
az network nsg rule update -g $RG --nsg-name ${VM}NSG \
  --name default-allow-ssh --source-address-prefixes "$MY_IP/32"

az network nsg rule create -g $RG --nsg-name ${VM}NSG \
  --name allow-web --priority 1010 --direction Inbound --access Allow \
  --protocol '*' --source-address-prefixes Internet --destination-port-ranges 80 443
```

Port 80 must stay open: Let's Encrypt uses it to check that you control the address before it issues the certificate, and Caddy redirects it to HTTPS. If your home IP address changes, rerun the two `MY_IP` lines to get back in over SSH.

**Auto-shutdown.** A daily shutdown protects the credit when you forget. The time is UTC:

```bash
az vm auto-shutdown -g $RG -n $VM --time 2200
```

The same settings are in the portal under the VM's **Networking** and **Auto-shutdown** pages, which help to see what the commands made.

## 3. Prepare the VM

Connect with SSH (from now on, commands run on the VM unless stated):

```bash
ssh azureuser@<your fqdn>
```

**Docker.** Docker's convenience script installs the Engine and the Compose plugin. Then add yourself to the `docker` group so you can run `docker` without `sudo`:

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
exit                              # log out and back in for the group to apply
```

```bash
ssh azureuser@<your fqdn>
docker compose version            # should print v2.27 or later
```

**Ollama.** RAGScope expects Ollama on the host, as on a laptop. The official script installs it as a system service:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

By default Ollama listens only on `127.0.0.1`, which the containers cannot reach. This setting makes it listen on every interface, and answer one request at a time:

```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf > /dev/null <<'EOF'
[Service]
Environment="OLLAMA_HOST=0.0.0.0"
Environment="OLLAMA_NUM_PARALLEL=1"
EOF
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

Port 11434 is still closed to the internet, because the security group only lets in 22, 80 and 443. Step 6 checks that.

Pull the CPU models and check that the containers' route to Ollama works (`172.17.0.1` is the VM's address on Docker's network):

```bash
ollama pull llama3.2:3b            # ~2.0 GB, generator and relevance judge
ollama pull qwen2.5:1.5b           # ~1.0 GB, RAGAS judge
curl -s http://172.17.0.1:11434/api/tags | head -c 200; echo
```

## 4. Deploy RAGScope

**Get the code.**

```bash
git clone https://github.com/samueladole/MDATS79.git ragscope
cd ragscope
```

This deploys the `main` branch. To deploy a fixed version, check out a release tag that includes `docker-compose.azure.yml`.

**Configure.** Start from the CPU defaults, then add two lines: `COMPOSE_FILE` makes every `docker compose` command below use both Compose files, and `RAGSCOPE_DOMAIN` is the address Caddy gets a certificate for:

```bash
cp .env.example .env
cat >> .env <<'EOF'

# ── Public deployment (docs/deployment_azure.md) ──────────────────────────────
COMPOSE_FILE=docker-compose.yml:docker-compose.azure.yml
RAGSCOPE_DOMAIN=<your fqdn>
EOF
```

Replace `<your fqdn>` with the address from step 2, for example `ragscope-ab.uksouth.cloudapp.azure.com`, with no `https://`.

**Create the logins.** Caddy reads the logins from `docker/caddy/users.caddy`, one `username hash` pair per line. Git ignores that file, so the hashes stay on the VM. Make a hash for each password; the command asks for the password twice and prints the hash:

```bash
docker run --rm -it caddy:2.11.9 caddy hash-password
cp docker/caddy/users.caddy.example docker/caddy/users.caddy
nano docker/caddy/users.caddy        # replace the example line with: reviewer <hash>
```

Create this file before the first start. If it is missing, Docker creates an empty folder with that name instead, and Caddy fails to start (see [Troubleshooting](#troubleshooting)).

**Start.**

```bash
docker compose up -d --build
docker compose ps
```

The first build takes several minutes. When all three services show `healthy`, Caddy has started. It fetches the certificate within a minute; `docker compose logs caddy` shows `certificate obtained successfully` when it has.

## 5. Load the data

The vector store starts empty. First download the prebuilt index, which brings the knowledge graph for the `graph` retrieval strategy, then build the vectors inside the container as on a laptop ([installation.md, step 5](installation.md#option-a-docker)):

```bash
docker compose exec ragscope python scripts/fetch_index.py
docker compose exec ragscope python pipeline/ingestion.py \
  --corpus all --chunk-size 512 --chunk-overlap 64
```

Run them in this order: `fetch_index.py` refuses to overwrite an existing corpus file, and ingestion rewrites the same file with identical chunk IDs, so the graph still matches. The download is about 260 MB. Embedding 30,850 passages on the VM's CPU takes a while: `fetch_index.py`'s notes estimate 20 to 40 minutes on a CPU. The data stays in the `chroma_data` volume and the `data/` folder, so you load it once.

## 6. Check the deployment

From your own computer:

```bash
FQDN=<your fqdn>
curl -sI https://$FQDN | head -1                          # HTTP/2 401: the login is required
curl -s -u reviewer:<password> https://$FQDN/_stcore/health; echo   # ok
nc -zv -w 5 $FQDN 8501; nc -zv -w 5 $FQDN 8000; nc -zv -w 5 $FQDN 11434   # all should time out
```

Then open `https://<your fqdn>` in a browser, log in, and run a question on the **Live Monitor** page. With scoring on, a query took a median of 69 s on a 16 GB laptop CPU ([configuration.md](configuration.md#performance-on-a-cpu)); expect something similar on the VM.

To see the rate limit at work, send 400 quick requests and count the answers. About 300 return 200 and the rest 429:

```bash
seq 400 | xargs -P 20 -I{} curl -s -o /dev/null -w '%{http_code}\n' \
  -u reviewer:<password> https://$FQDN/_stcore/health | sort | uniq -c
```

## 7. Share it with reviewers

Send each reviewer the address, a username and a password. Separate logins let you remove one person without changing everyone's password.

**Add or remove a login.** Edit `docker/caddy/users.caddy` on the VM, then recreate Caddy so it reads the file again:

```bash
docker compose up -d --force-recreate caddy
```

**What reviewers should know:**

- The browser asks for the username and password once per session.
- Answers come from small CPU models and take a minute or more. Questions queue: one runs at a time.
- Uploads on the Knowledge Base page are limited to 10 MB. Each upload starts a knowledge-graph build that keeps the CPU busy and slows everyone's queries, so ask reviewers to upload only when they need to.

**Change the limits.** Add these to `.env` and run `docker compose up -d caddy`:

```bash
RAGSCOPE_RATE_EVENTS=600     # requests allowed per IP address per window (default 300)
RAGSCOPE_RATE_WINDOW=1m      # the window (default 1m)
```

Raise them if several reviewers share one IP address, for example on a university network, and see 429 errors.

## 8. Day-to-day operation

Commands on the VM, from the `ragscope` folder:

| Task | Command |
|---|---|
| Logs | `docker compose logs -f caddy ragscope` |
| Status | `docker compose ps` |
| Restart everything | `docker compose restart` |
| Update to the latest code | `git pull && docker compose up -d --build` |
| Stop the containers (data kept) | `docker compose down` |

Commands on your computer:

| Task | Command |
|---|---|
| Switch the VM off (stops compute billing) | `az vm deallocate -g $RG -n $VM` |
| Switch it on | `az vm start -g $RG -n $VM` |
| Check its state | `az vm show -d -g $RG -n $VM --query powerState -o tsv` |
| Delete everything, for good | `terraform destroy` in `deploy/azure` (Option A), or `az group delete --name $RG --yes` (Option B) |

Deallocate the VM: shutting it down from inside (`sudo shutdown`) leaves it **Stopped**, and Azure still bills a stopped VM. Only **Stopped (deallocated)** stops the compute charge; the disk and IP address still cost about $9 a month ([Microsoft's VM states page](https://learn.microsoft.com/en-us/azure/virtual-machines/states-billing)). After a daily auto-shutdown, check that the state shows deallocated.

After `az vm start`, Docker, the containers and Ollama all start by themselves, and the address stays the same.

## Troubleshooting

**The app container keeps restarting, and its log says it timed out waiting for Ollama.** The container cannot reach Ollama. On the VM, check `systemctl status ollama`, that `/etc/systemd/system/ollama.service.d/override.conf` exists, and that `curl http://172.17.0.1:11434/api/tags` lists the models. Restart Ollama after any change.

**The browser shows a certificate error, or Caddy's log shows an ACME error.** Let's Encrypt could not reach the VM. Check that `RAGSCOPE_DOMAIN` in `.env` matches the `fqdn` exactly, that `nslookup <your fqdn>` returns the VM's IP address, and that the `allow-web` rule opens port 80. Keep the `caddy_data` volume: Let's Encrypt limits how often it reissues certificates for the same name, and `docker compose down -v` deletes the saved one.

**Caddy exits, and its log mentions `users.caddy`.** The file was missing at the first start, and Docker created a folder in its place. Run `docker compose down`, `rmdir docker/caddy/users.caddy`, create the file as in step 4, and start again.

**Login works, but pages stop loading with error 429.** Several people share one IP address. Raise `RAGSCOPE_RATE_EVENTS` (step 7).

**Queries fail or the VM freezes under load.** It is short of memory. Check with `free -h` on the VM. Setting `RAGAS_RELEVANCE_JUDGE_MODEL=` (empty) in `.env` uses a single judge model, the lightest setup, at the cost of a less informative context relevance score ([configuration.md](configuration.md#performance-on-a-cpu)); run `docker compose up -d` afterwards.

**`az vm create` fails with a quota error** ("exceeding approved ... quota"). The subscription has no room for that size's family in the region. Go back to [Check that you can create the VM](#check-that-you-can-create-the-vm) and pick a size or region with free quota.

**`az vm create` fails with `RequestDisallowedByAzure` or a policy error.** Your subscription does not allow that region. `az policy assignment list -o table` shows any policies; pick a region they allow.

**`az vm create` fails over the disk controller or VM generation.** The size needs a Gen2 image that supports NVMe. `Ubuntu2404` is one; if you change the image, choose one that is too, or drop `--disk-controller-type NVMe` for a size that also supports SCSI.

## Next steps

These are outside this guide:

- **Your own domain name:** point a DNS record at the VM's IP address and set `RAGSCOPE_DOMAIN` to it.
- **Microsoft Entra ID sign-in** instead of passwords, for example with an authenticating proxy in front of Caddy.
- **The research models** (Llama 3 8B, Mistral 7B, Qwen2.5 7B judge): these need a GPU VM, which student subscriptions usually have no quota for.
- **Azure Container Apps**, so Azure manages the containers. Ollama and ChromaDB would need their own hosting.
- **Deployment from CI:** build the image in GitHub Actions and pull it on the VM, instead of building there.
- **Set up the VM from Terraform too:** a cloud-init script in the VM's `custom_data` could run step 3 (Docker, Ollama, the models) on first boot.
- **Remote Terraform state:** keep `terraform.tfstate` in an Azure Storage account instead of on your computer, so it survives a lost laptop.
