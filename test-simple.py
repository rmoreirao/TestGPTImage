import base64
from openai import OpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

endpoint = "https://foundry-aif-z335k2fzca4xm.services.ai.azure.com/openai/v1"
deployment_name = "gpt-image-2"
token_provider = get_bearer_token_provider(DefaultAzureCredential(), "https://ai.azure.com/.default")

client = OpenAI(
    base_url=endpoint,
    api_key=token_provider
)

raw_response = client.images.with_raw_response.generate(
    model=deployment_name,
    prompt="a small black dot on a white background",
    n=1,
    size="1024x1024",
    quality="low",
)

print(f"Status: {raw_response.status_code}")
print("Headers:")
for header_name, header_value in raw_response.headers.items():
    print(f"  {header_name}: {header_value}")

img = raw_response.parse()
image_bytes = base64.b64decode(img.data[0].b64_json)
with open("output.png", "wb") as f:
    f.write(image_bytes)
