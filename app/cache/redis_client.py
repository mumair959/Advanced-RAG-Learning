import redis
import json

class RedisClient:
    def __init__(self):
        self.client = redis.Redis(host='localhost', port=6379, decode_responses=True)

    def get(self, key):
        value = self.client.get(key)
        return json.loads(value) if value else None

    def set(self, key, value, ex=3600):
        self.client.set(key, json.dumps(value), ex=ex)

    def build_cache_key(self, prefix, query):
        return f"{prefix}:{query.lower().strip()}"