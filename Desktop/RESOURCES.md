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
- **You have an existing Tyger service.** In **Compute resources**, add or select the service, then use **Add tool** to enter its deployment settings. Choose **Check access** after saving.
- **SNRAware is installed only on this computer, or you want to install it yourself.** Microsoft’s instructions describe standalone inference. REDEEM Desktop connects to SNRAware over SSH or Tyger. A local SNRAware installation runs separately from Desktop. [Microsoft’s SNRAware setup instructions](https://microsoft.github.io/SNRAware/#get-started)
- **You want to denoise in Desktop now.** Choose **BM4D** in **DE → Method & params**. It runs locally and needs no compute resource setup.

### Use an SSH installation already in place

1. If your SNRAware tool already appears under the computer in **Compute resources**, select it in **DE → Method & params → Compute** after choosing **SNRAware**. From the Add tool window, **Use saved SNRAware tool…** returns you to the saved tool in **Compute resources**.
2. To configure an installed model, select its **Model size** and your **Sign-in**, then choose **Find installed SNRAware**. REDEEM checks common installation locations inside your remote home directory. It fills in the launcher, source folder and Git commit, and the checkpoint path and SHA-256. Review the installation REDEEM found before saving.
3. If the installation is elsewhere, enter its remote installation folder under **Show advanced settings** and try again. The launcher, paths and version pins can also be edited there. After saving, select the tool in **Compute resources** and choose **Check access** to verify its runtime prerequisites.

Finding the installation reads settings from the selected computer over SSH. OpenSSH must already trust that computer’s host key.

## Advanced setup

1. To add a computer or service, choose **Add resource**. Select **SSH computer** for a remote workstation, **Tyger service** for a Tyger deployment, or **BART on this computer** for a native or WSL BART installation. For an SSH computer, the hostname is used when the name is left blank.
2. Select that resource and choose **Add tool**. Add BART or SNRAware under the same SSH computer. REDEEM can reuse a saved sign-in for another tool on that computer. SSH agent sign-in needs the remote username. To use a particular key, choose the corresponding private key file. Tyger uses the current Tyger CLI sign-in.
3. Enter the values from the tool installation or deployment and select **Save**. For remote BART, enter the executable and dedicated work folder. Set a GPU index for GPU use, or leave it blank for CPU. For SNRAware over SSH, use **Find installed SNRAware** to fill the deployed launcher, source folder and Git commit, and the matching model file and SHA-256. For Tyger, use the deployment's container image, model path and SHA-256, and Python path. Expand **Show advanced settings** to change execution defaults or local work locations. Use the connection and tool settings supplied by your deployment.
4. Select a saved tool and click **Check access**. The check runs in the background and can be canceled. It checks access and relevant prerequisites, without starting a reconstruction or denoising job.
5. Open **Method & params** in RE or DE to see the enabled, compatible tools from the saved catalogue. Use **Edit** to change or disable a local resource or tool. Shared definitions are read-only. **Reload** refreshes settings saved in another window. **Help** opens a short setup guide.

The catalogue and check records stay with the local REDEEM installation. The desktop session stores the selected compute binding identity with the method settings.

## Site profile format

Anyone who manages or knows the deployment can prepare one JSON file per SNRAware deployment or model. The filename can vary. The file supplies the deployment and model settings. Users select their sign-in on their own computer.

Example Tyger profile. Replace the sample service, image, model checksum and container paths with the site's values.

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
