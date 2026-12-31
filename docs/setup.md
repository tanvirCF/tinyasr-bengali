# Connecting the accounts

The workflow reads three secrets and two variables of the GitHub repository. Run the commands from
a clone of it; `gh secret set` asks for the value, so it does not end up in the shell history.

## Kaggle

The account must be verified by phone, otherwise Kaggle offers neither GPUs nor internet access.

1. Create a token under [Settings → API](https://www.kaggle.com/settings/api).
2. Store it, and your user name:

   ```bash
   gh secret set KAGGLE_API_TOKEN
   gh variable set KAGGLE_USERNAME --body YOUR_KAGGLE_NAME
   ```

## Hugging Face

1. Create a [token](https://huggingface.co/settings/tokens) with write access.
2. Store it, and the name of the model to publish:

   ```bash
   gh secret set HF_TOKEN
   gh variable set HF_MODEL_ID --body YOUR_HF_NAME/tinyasr-bengali
   ```

## Google Drive

1. Install [rclone](https://rclone.org/install/) and connect it. The `drive.file` scope only lets
   it see files that it created itself:

   ```bash
   rclone config create gdrive drive scope=drive.file
   ```

2. Store the connection:

   ```bash
   rclone config show gdrive | gh secret set RCLONE_CONF
   ```

Runs appear in the Drive folder `tinyasr-bengali/`.

## Kaggle in an AI assistant

Kaggle's official MCP server, `https://www.kaggle.com/mcp`, lets an assistant look at the notebook
runs and quota of your account. The workflow does not need it.
