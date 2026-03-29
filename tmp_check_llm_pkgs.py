import importlib.util
print('openai', importlib.util.find_spec('openai') is not None)
print('anthropic', importlib.util.find_spec('anthropic') is not None)
print('groq', importlib.util.find_spec('groq') is not None)
