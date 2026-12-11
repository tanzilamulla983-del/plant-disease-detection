import hashlib
import secrets
import sqlite3
from pathlib import Path


DATABASE_FILE = Path("users.db")


def get_connection():
    connection = sqlite3.connect(DATABASE_FILE)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000
    ).hex()


def create_user(name, email, password):
    normalized_email = email.strip().lower()
    salt = secrets.token_hex(16)

    with get_connection() as connection:
        try:
            connection.execute(
                """
                INSERT INTO users (
                    name,
                    email,
                    password_salt,
                    password_hash
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    normalized_email,
                    salt,
                    hash_password(password, salt)
                )
            )
            return True, "Account created. You can now sign in."
        except sqlite3.IntegrityError:
            return False, "An account already exists for this email."


def authenticate_user(email, password):
    normalized_email = email.strip().lower()

    with get_connection() as connection:
        user = connection.execute(
            """
            SELECT name, email, password_salt, password_hash
            FROM users
            WHERE email = ?
            """,
            (normalized_email,)
        ).fetchone()

    if user is None:
        return None

    if hash_password(password, user["password_salt"]) != user["password_hash"]:
        return None

    return {
        "name": user["name"],
        "email": user["email"]
    }
