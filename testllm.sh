# curl -X POST http://192.168.0.245:8520/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -H "Accept: application/json" \
#     -d '{
#         "model": "/models/TinyLlama-1.1B-Chat-v1.0",
#         "messages":[{"role": "system", "content": "You are a helpful assistant."},
#                     {"role": "user", "content": "Where is New York? Tell me in a single sentence."}],
#         "max_tokens": 32,
#         "temperature": 0
#     }'


# Call the server using curl (OpenAI-compatible API):
curl http://192.168.0.245:8520/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"/models/Llama-3.2-11B-Vision-Instruct\",
    \"messages\": [
      {
        \"role\": \"system\",
        \"content\": \"You are a helpful assistant.\"
      },
      {
        \"role\": \"user\",
        \"content\": [
          {
            \"type\": \"text\",
            \"text\": \"Describe the natural environment in the image.\"
          },
          {
            \"type\": \"image\",
            \"image\": \"$(cat test.b64)\"
          }
        ]
      }
    ],
    \"max_tokens\": 64,
    \"temperature\": 0
  }"

