# Compute resources in REDEEM Desktop

Open **Compute resources** in the main window footer. Saved computers and services appear with their configured tools. FFT, PF + POCS and BM4D run on this computer and need no setup.

## Connect SNRAware

A REDEEM site profile is an optional JSON file that describes an existing SNRAware installation on an SSH computer or Tyger service. It is created separately for REDEEM. If you have one, use the guided import.

1. In **Compute resources → Connect SNRAware…**, choose **Import REDEEM site profile…** and select the file.
2. Confirm the site and destination. For Tyger, use **Sign in** to open the Tyger CLI sign-in in your browser. For SSH, select a saved sign-in for that computer or enter your SSH username. REDEEM can use your SSH agent. A private key file reference can be selected in the advanced options.
3. Choose **Save and check access**. The app saves the tool to your local catalogue and shows the connection and prerequisite checks. If a check fails, you can fix the sign-in and retry in the same window. Close the setup and select the tool in **DE → Method & params** to use it.

When DE has no configured SNRAware tool, its setup shortcut opens the same Compute resources workflow. The shortcut keeps your DE settings draft available.

### Set up without a site profile

Choose **I don’t have a profile** in the connection window for these options.

- **SNRAware is already set up on an SSH computer.** Choose **Compute resources → Connect SNRAware → Find SNRAware on an SSH computer** and select the computer. You can also use **Add tool → SNRAware** on a saved SSH computer. [Use an SSH installation already in place](#use-an-ssh-installation-already-in-place)
- **You have an existing Tyger service.** Use the [fresh-install Tyger steps](#connect-to-tyger-on-a-fresh-windows-installation) with its URL and deployment settings.
- **SNRAware is installed only on this computer, or you want to install it yourself.** Microsoft’s instructions describe standalone inference. REDEEM Desktop connects to SNRAware over SSH or Tyger. A local SNRAware installation runs separately from Desktop. [Microsoft’s SNRAware setup instructions](https://microsoft.github.io/SNRAware/#get-started)
- **You want to denoise in Desktop now.** Choose **BM4D** in **DE → Method & params**. It runs locally and needs no compute resource setup.

### Connect to Tyger on a fresh Windows installation

Tyger runs SNRAware on a remote service. On your computer, the Tyger command-line tool signs you in. In REDEEM, a **Sign-in** entry such as `tyger-tep-session` is a local reference to a Tyger service. Desktop creates a sign-in entry when you save a Tyger tool. The CLI keeps your credentials in its own local cache. REDEEM uses the current CLI sign-in and checks that it matches the tool’s service URL. If you switch services, sign in to the new service before checking or running its tool.

1. Get the service’s HTTPS URL and confirm that the account you will use has permission to run jobs there. If someone already runs SNRAware on that service, ask for their REDEEM site profile or the deployment values listed below. A site profile is a separate `.json` file that you or the person running the deployment can create from the [example below](#site-profile-format).
2. Download the Windows Tyger CLI archive, extract `tyger.exe`, and add its folder to your Windows user `PATH`. Open a new PowerShell and run `tyger --version`. Restart REDEEM if it was open when you changed `PATH`. [Official Tyger CLI releases](https://github.com/microsoft/tyger/releases)
3. If you have the profile, open **Compute resources → Connect SNRAware… → Import REDEEM site profile…**. Select the JSON, confirm the destination, click **Sign in**, and complete the browser sign-in. Back in REDEEM, choose **Save and check access**. If the CLI is already signed in to the same service, you can go straight to **Save and check access**.
4. If you have the service and deployment values but no profile, sign in from PowerShell using the commands below. In **Compute resources → Add resource**, choose **Tyger service**, give it a name, enter the same **Service URL**, and save. Select the resource and choose **Add tool**. Fill in the deployment fields, choose **Use Tyger CLI sign-in** and save. Select the saved tool and click **Check access**.
5. In **DE → Method & params**, choose **SNRAware**, select the new tool under **Compute**, and click **Apply**. Open a small test image you are allowed to send to that service, then click **DE** to run.

Replace the example URL with your own service URL when signing in from PowerShell.

```powershell
$tygerServiceUrl = 'https://tyger.example.org'
tyger login $tygerServiceUrl
tyger login status
```

If **Check access** reports a service mismatch, compare the URL shown by `tyger login status` with the saved **Service URL**, sign in to that URL and check again. A successful check confirms that the CLI can reach that service with your credentials. The first DE run checks that Tyger can start the configured container on a GPU and that the worker can load the configured model. [Official Tyger sign-in guide](https://microsoft.github.io/tyger/guides/login.html)

#### Values for manual setup

| Field in REDEEM | Where to get the value |
| --- | --- |
| **Service URL** | The HTTPS address used to sign into the Tyger deployment. For an Azure service you operate, use the deployed `api.domainName` with `https://`. |
| **Executable or launcher** | Keep the default `tyger` if `tyger --version` works in PowerShell. This is the CLI on your Windows computer. |
| **Container image / digest** | Copy the registry image reference from the working Tyger job definition or from your container deployment. The Tyger compute environment needs permission to pull it. |
| **Model path inside container** | The checkpoint’s absolute path as seen by Python in the running container. |
| **Model SHA-256 (64 hex)** | The SHA-256 of that exact checkpoint. A deployment owner can provide it or compute it from the checkpoint with `sha256sum` on Linux or `Get-FileHash -Algorithm SHA256` on Windows. Enter the 64 hexadecimal characters in lowercase. |
| **Python path inside container** | The absolute path to the Python interpreter in the image that can import the worker’s dependencies. |
| **Node pool (optional)** | Under **Show advanced settings**, enter the GPU pool name if your service requires a particular pool. Otherwise leave it blank. |

Keep credentials in Tyger’s sign-in mechanism. The REDEEM JSON contains the endpoint and tool settings. A Tyger job YAML can document the deployed image and its run settings, and a Tyger installation YAML configures the service itself. Use **Import REDEEM site profile…** with the JSON schema below.

### If you do not have a Tyger service yet

To operate your own Tyger service for Desktop, start with Microsoft’s Azure installation guide. You need an Azure subscription, permissions to set up access in Microsoft Entra ID, and a Tyger deployment with GPU compute. Give your account permission to run jobs. Then publish or obtain a CUDA-capable container that the service can pull. The current REDEEM Tyger worker uses NumPy, PyTorch with CUDA, Tinker’s denoising API and a compatible TorchScript checkpoint. When the deployment is ready, use its HTTPS URL and container values in the connection steps above. [Microsoft’s Azure Tyger installation guide](https://microsoft.github.io/tyger/introduction/installation/cloud-installation.html)

If you have a GPU workstation and want to set up the public SNRAware package yourself, use Microsoft’s SNRAware instructions, then connect to that workstation from Desktop using SSH. This path uses the public SNRAware installation. For denoising entirely within Desktop on your computer, choose **BM4D**. [Microsoft’s SNRAware setup instructions](https://microsoft.github.io/SNRAware/#get-started)

### Use an SSH installation already in place

1. If your SNRAware tool already appears under the computer in **Compute resources**, select it in **DE → Method & params → Compute** after choosing **SNRAware**. From the Add tool window, **Use saved SNRAware tool…** returns you to the saved tool in **Compute resources**.
2. To configure an installed model, select its **Model size** and your **Sign-in**, then choose **Find installed SNRAware**. REDEEM checks common installation locations inside your remote home directory. It fills in the launcher, source folder and Git commit, and the checkpoint path and SHA-256. Review the installation REDEEM found before saving.
3. If the installation is elsewhere, enter its remote installation folder under **Show advanced settings** and try again. The launcher, paths and version pins can also be edited there. After saving, select the tool in **Compute resources** and choose **Check access** to verify its runtime prerequisites.

Finding the installation reads settings from the selected computer over SSH. OpenSSH must already trust that computer’s host key.

## Find BART on an SSH computer

1. In **Compute resources**, select a saved SSH computer and choose **Add tool → BART**. You can also **Edit** a saved SSH BART tool. Select your saved SSH sign-in, then click **Find installed BART**.
2. REDEEM checks the remote SSH search path and common locations under your remote home directory for a compatible BART executable. If it finds several, choose the one you want. If BART is in a different location, open **Show advanced settings**, enter its build folder or installation prefix in **Installation folder (optional)** and try again. You can also enter the executable path directly.
3. Review the executable and remote work folder. Discovery suggests a per-user work folder when the field is still at its default and keeps your edited work folder and GPU choice. Use the reported NVIDIA GPU indices as a guide, or leave the GPU index blank for CPU. Choose **Save**, then select the saved tool and click **Check access**.

BART must already be installed on the selected computer. Discovery uses your existing SSH sign-in and trusted host key.

## Advanced setup

1. To add a computer or service, choose **Add resource**. Select **SSH computer** for a remote workstation, **Tyger service** for a Tyger deployment, or **BART on this computer** for a native or WSL BART installation. For an SSH computer, the hostname is used when the name is left blank.
2. Select that resource and choose **Add tool**. Add BART or SNRAware under the same SSH computer. REDEEM can reuse a saved sign-in for another tool on that computer. SSH agent sign-in needs the remote username. To use a particular key, choose the corresponding private key file. Tyger uses the current Tyger CLI sign-in.
3. Enter the values from the tool installation or deployment and select **Save**. For remote BART, use [Find installed BART](#find-bart-on-an-ssh-computer) or enter the executable and dedicated work folder yourself. For SNRAware over SSH, use **Find installed SNRAware** to fill the deployed launcher, source folder and Git commit, and the matching model file and SHA-256. For Tyger, use the deployment's container image, model path and SHA-256, and Python path. Expand **Show advanced settings** to change execution defaults or local work locations. Use the connection and tool settings supplied by your deployment.
4. Select a saved tool and click **Check access**. The check runs in the background and can be canceled. It checks access and relevant prerequisites, without starting a reconstruction or denoising job.
5. Open **Method & params** in RE or DE to see the enabled, compatible tools from the saved catalogue. Use **Edit** to change or disable a local resource or tool. Shared definitions are read-only. **Reload** refreshes settings saved in another window. **Help** opens a short setup guide.

The catalogue and check records stay with the local REDEEM installation. The desktop session stores the selected compute binding identity with the method settings.

## Site profile format

Anyone who manages or knows the deployment can prepare one JSON file per SNRAware deployment or model. The filename can vary. The file supplies the deployment and model settings. Users select their sign-in on their own computer.

Save this example as `snraware-tyger.json` in UTF-8. Replace the sample name, service URL, image, model checksum and container paths with your deployment’s values.

```json
{
  "schema_version": 1,
  "name": "Example research site",
  "endpoint": "https://tyger.example.org",
  "runtime": {
    "kind": "tyger",
    "image": "registry.example.org/snraware:v1",
    "model_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "model_path": "/models/snraware.pt",
    "runtime_python": "/opt/venv/bin/python"
  }
}
```

For SSH, use a hostname as the endpoint and set `runtime.kind` to `ssh_snraware`. Supply the absolute remote paths `executable`, `source` and `model`, the 40-character `source_commit`, and the 64-character `model_sha256`. Optional fields are `model_name` (small, medium or large), `remote_root`, `gpu_device` and `timeout_seconds`. Tyger profiles can set `node_pool`, `cpu`, `timeout_seconds` and `poll_seconds`. The app uses its local Tyger CLI and local job-record directory.

SSH access checks use the host keys already trusted by OpenSSH. For a first connection, confirm the key fingerprint with the site and establish trust in OpenSSH.

[Getting started](INPUTS.md)
