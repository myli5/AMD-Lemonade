from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")

for prompt in ["Thanks!", "Prove that the square root of 2 is irrational, step by step."]:
    r = client.chat.completions.create(model="auto", max_tokens=60,
                                       messages=[{"role": "user", "content": prompt}])
    print(f"{prompt[:40]:<42} -> {r.model}  ({r.x_router['tier']})")
