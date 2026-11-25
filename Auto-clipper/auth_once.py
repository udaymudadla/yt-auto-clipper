from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
flow = InstalledAppFlow.from_client_secrets_file("client_secret.json", SCOPES)
creds = flow.run_local_server(port=0)

print("\n--- SAVE THESE 3 VALUES FOR GITHUB SECRETS ---")
print("YT_CLIENT_ID:", creds.client_id)
print("YT_CLIENT_SECRET:", creds.client_secret)
print("YT_REFRESH_TOKEN:", creds.refresh_token)
