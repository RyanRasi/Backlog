import aiohttp
import asyncio
import time
from tqdm import tqdm
import requests
import csv
import time
import os
from dotenv import load_dotenv
import aiohttp
import asyncio
import time
import csv
from tqdm import tqdm
import pandas as pd
import os
import pandas as pd
import os

load_dotenv()

LIMIT = 500
RETRY_DELAY = 1
MAX_RETRIES = 5
CLIENT_ID = os.getenv("IGDB_CLIENT_ID")
CLIENT_SECRET = os.getenv("IGDB_CLIENT_SECRET")

IGDB_URL = "https://api.igdb.com/v4"

CONCURRENT_REQUESTS = 5

async def fetch_full_table(endpoint, token_manager):

    offset = 0
    all_rows = []

    connector = aiohttp.TCPConnector(limit_per_host=5)

    async with aiohttp.ClientSession(connector=connector) as session:
        with tqdm(desc=f"Fetching {endpoint}", unit="rows") as pbar:

            while True:
                for attempt in range(MAX_RETRIES):
                    token = token_manager.get_valid_token()

                    headers = {
                        "Client-ID": token_manager.client_id,
                        "Authorization": f"Bearer {token}"
                    }

                    query = f"""
                    fields *;
                    limit {LIMIT};
                    offset {offset};
                    sort id asc;
                    """

                    try:
                        async with session.post(
                            f"https://api.igdb.com/v4/{endpoint}",
                            headers=headers,
                            data=query
                        ) as resp:

                            if resp.status == 401:
                                token_manager.refresh()
                                continue

                            if resp.status >= 500:
                                await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                                continue

                            if resp.status != 200:
                                text = await resp.text()
                                raise Exception(f"{endpoint} error {resp.status}: {text}")

                            batch = await resp.json()
                            break

                    except Exception:
                        if attempt == MAX_RETRIES - 1:
                            print(f"Failed {endpoint} offset {offset}")
                            return all_rows
                        await asyncio.sleep(RETRY_DELAY * (attempt + 1))

                if not batch:
                    break

                all_rows.extend(batch)
                pbar.update(len(batch))

                offset += LIMIT

                await asyncio.sleep(0.25)

                if len(batch) < LIMIT:
                    break

    print(f"{endpoint}: {len(all_rows)} rows")
    return all_rows

def igdb_request(endpoint: str, query: str, client_id: str, access_token: str):
    headers = {
        "Client-ID": client_id,
        "Authorization": f"Bearer {access_token}"
    }

    url = f"{IGDB_URL}/{endpoint}"

    response = requests.post(url, headers=headers, data=query)
    response.raise_for_status()

    return response.json()

def clean_value(value):
    if isinstance(value, (list, dict)):
        value = str(value)

    if isinstance(value, str):
        value = value.replace("\n", " ").replace("\r", " ")

    return value


def get_total_count_of_platform(platform_id: int):
    # Get total count of game for a platform
    endpoint = "games/count"
    query = f"where release_dates.platform = {platform_id};"
    total_count = igdb_request(endpoint, query, CLIENT_ID, get_bearer_token(CLIENT_ID, CLIENT_SECRET)["access_token"])["count"]
    print(f"Count is: {total_count}")
    return total_count


# ---- FETCH WITH RETRY + AUTO REFRESH ----
async def fetch_page(session, token_manager, offset, platform_id):
    for attempt in range(MAX_RETRIES):
        access_token = token_manager.get_valid_token()

        headers = {
            "Client-ID": token_manager.client_id,
            "Authorization": f"Bearer {access_token}"
        }

        query = f"""
        fields *;
        where release_dates.platform = {platform_id};
        sort name asc;
        limit {LIMIT};
        offset {offset};
        """

        try:
            async with session.post(f"{IGDB_URL}/games", headers=headers, data=query) as resp:
                
                # 🔐 Token expired → refresh and retry immediately
                if resp.status == 401:
                    token_manager.refresh()
                    continue

                # 🔁 Retry on transient errors
                if resp.status >= 500:
                    await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                    continue

                if resp.status != 200:
                    text = await resp.text()
                    raise Exception(f"Error {resp.status}: {text}")

                return await resp.json()

        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                print(f"Failed after retries (offset {offset}): {e}")
                return []
            await asyncio.sleep(RETRY_DELAY * (attempt + 1))

    return []

# ---- ASYNC PAGINATION WITH PROGRESS ----
async def fetch_all_games_async(platform_id, token_manager):
    connector = aiohttp.TCPConnector(limit_per_host=CONCURRENT_REQUESTS)

    total_count = get_total_count_of_platform(platform_id)

    all_games = []
    offset = 0

    async with aiohttp.ClientSession(connector=connector) as session:
        with tqdm(total=total_count, desc="Fetching PS3 Games", unit="game") as pbar:

            while True:
                tasks = []

                for i in range(CONCURRENT_REQUESTS):
                    tasks.append(
                        fetch_page(
                            session,
                            token_manager,
                            offset + i * LIMIT,
                            platform_id
                        )
                    )

                results = await asyncio.gather(*tasks)

                batch_count = 0

                for batch in results:
                    if batch:
                        all_games.extend(batch)
                        batch_count += len(batch)
                        pbar.update(len(batch))

                if batch_count == 0:
                    break

                offset += LIMIT * CONCURRENT_REQUESTS

                # safety delay (avoid rate limits)
                await asyncio.sleep(0.3)

                if batch_count < LIMIT * CONCURRENT_REQUESTS:
                    break

    return all_games

# ---- NORMALIZE (SAFE CSV) ----
def normalize_games(games):
    all_keys = set()

    for g in games:
        all_keys.update(g.keys())

    headers = sorted(all_keys)

    normalized = []

    for g in games:
        row = {}
        for key in headers:
            value = clean_value(g.get(key, ""))

            if isinstance(value, (list, dict)):
                value = str(value)
            row[key] = value

        normalized.append(row)

    return normalized, headers


# ---- TOKEN MANAGER ----
class TokenManager:
    def __init__(self, client_id, client_secret):
        self.client_id = client_id
        self.client_secret = client_secret
        self.token_data = None

    def get_valid_token(self):
        if not self.token_data or time.time() >= self.token_data["expires_at"]:
            self.refresh()
        return self.token_data["access_token"]

    def refresh(self):
        print("Refreshing bearer token...")
        self.token_data = get_bearer_token(self.client_id, self.client_secret)

def get_bearer_token(client_id: str, client_secret: str) -> dict:
    """
    Returns access token + expiry info from Twitch OAuth.
    """

    TOKEN_URL = "https://id.twitch.tv/oauth2/token"

    params = {
        "client_id": client_id,
        "client_secret": client_secret,
        "grant_type": "client_credentials"
    }

    response = requests.post(TOKEN_URL, params=params)
    response.raise_for_status()

    data = response.json()

    return {
        "access_token": data["access_token"],
        "expires_in": data["expires_in"],
        "token_type": data["token_type"],
        "expires_at": time.time() + data["expires_in"]
    }


def save_parquet(data, name):
    os.makedirs("bronze", exist_ok=True)
    path = f"bronze/{name}.parquet"

    df = pd.DataFrame(data)
    df.to_parquet(path, engine="pyarrow", index=False)

    print(f"Saved {name} → {path}")

tables = [
    "genres",
    "themes",
    "platforms",
    "game_modes",
    "player_perspectives",
    "keywords",
]

tables += [
    "companies",
    "involved_companies",
]

tables += [
    "release_dates",
    "age_ratings",
    "websites",
]

tables += [
    "franchises",
    "collections",
    "game_engines",
]

async def build_full_bronze(token_manager):
    tables = [
    #"genres", "themes", "platforms",
    #"game_modes", "player_perspectives",
    #"keywords",
    #"companies", "involved_companies",
    #"release_dates", "age_ratings", "websites",
    #"franchises", "collections", "game_engines",
    #"release_date_regions",
    #"age_rating_organizations",
    #"age_rating_categories",
    #"game_types", "game_statuses",
    #"covers", "external_games", "language_supports", 
    "languages", "language_support_types", "alternative_names"
    ]

    for table in tables:
        print(f"\n--- {table} ---")
        data = await fetch_full_table(table, token_manager)
        save_parquet(data, table)

if __name__ == "__main__":
    token_manager = TokenManager(CLIENT_ID, CLIENT_SECRET)

    # games (already filtered to PS3)
    games = asyncio.run(fetch_all_games_async(9, token_manager))
    save_parquet(games, "ps3_games")

    # full lookup tables
    asyncio.run(build_full_bronze(token_manager))