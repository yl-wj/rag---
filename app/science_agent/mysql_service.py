"""An isolated, loopback-only native MySQL instance for this research workspace."""

from dataclasses import replace
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import time

from dotenv import dotenv_values, set_key
import pymysql

from .config import PROJECT_ROOT, Settings
from .mysql_backend import connect_mysql


STATE_DIR = PROJECT_ROOT / "output/science_agent/mysql"
ADMIN_ENV = PROJECT_ROOT / ".env.science.mysql"
APP_ENV = PROJECT_ROOT / ".env.science"


def admin_connection(settings):
    credentials = dotenv_values(ADMIN_ENV)
    return pymysql.connect(host=settings.mysql_host, port=settings.mysql_port, user="root",
                           password=credentials.get("SCIENCE_MYSQL_ROOT_PASSWORD", ""),
                           autocommit=True, charset="utf8mb4", connect_timeout=3)


def mysql_status(settings):
    try:
        with connect_mysql(settings) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT VERSION() AS version, DATABASE() AS db")
                row = cursor.fetchone()
        return {"ready": True, "host": settings.mysql_host, "port": settings.mysql_port,
                "database": row["db"], "version": row["version"]}
    except pymysql.MySQLError:
        return {"ready": False, "host": settings.mysql_host, "port": settings.mysql_port}


def start_mysql(settings):
    status = mysql_status(settings)
    if status["ready"]:
        return status
    if settings.mysql_host != "127.0.0.1" or settings.mysql_port == 3306:
        raise ValueError("自动启动仅用于独立的本机实例；请为已有 MySQL 显式配置账号与数据库")
    with socket.socket() as probe:
        if probe.connect_ex((settings.mysql_host, settings.mysql_port)) == 0:
            raise ValueError("目标 MySQL 端口已有实例但应用连接失败；不会修改该实例，请检查独立配置")
    executable = shutil.which("mysqld")
    if not executable:
        raise ValueError("未找到 mysqld；请将 MySQL bin 目录加入 PATH，或自行启动 MySQL 并配置 SCIENCE_MYSQL_*")
    basedir = Path(executable).resolve().parents[1]
    datadir = STATE_DIR / "data"
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if not (datadir / "mysql").exists():
        datadir.mkdir(parents=True, exist_ok=True)
        result = subprocess.run([executable, "--no-defaults", "--initialize-insecure", f"--basedir={basedir}",
                                 f"--datadir={datadir}", "--console"], capture_output=True, timeout=120)
        (STATE_DIR / "initialize.log").write_bytes(result.stdout + result.stderr)
        if result.returncode:
            raise ValueError("独立 MySQL 初始化失败，请查看 output/science_agent/mysql/initialize.log")
    config = STATE_DIR / "my.ini"
    config.write_text("\n".join([
        "[mysqld]", f"basedir={basedir.as_posix()}", f"datadir={datadir.as_posix()}",
        "bind-address=127.0.0.1", f"port={settings.mysql_port}", "mysqlx=0", "skip-log-bin",
        "character-set-server=utf8mb4", "collation-server=utf8mb4_bin", "innodb_ft_min_token_size=2",
        "innodb_buffer_pool_size=64M", "innodb_redo_log_capacity=64M", "max_connections=20",
        "performance_schema=OFF", "table_open_cache=256", "max_allowed_packet=64M",
        f"pid-file={(STATE_DIR / 'mysqld.pid').as_posix()}", f"log-error={(STATE_DIR / 'mysql-error.log').as_posix()}", "",
    ]), encoding="utf-8")
    with (STATE_DIR / "console.log").open("ab") as log:
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        process = subprocess.Popen([executable, f"--defaults-file={config}", "--console"],
                                   stdout=log, stderr=log, cwd=STATE_DIR, **options)
    admin = None
    for _ in range(100):
        if process.poll() is not None:
            raise ValueError("独立 MySQL 未启动，请查看 output/science_agent/mysql/console.log")
        try:
            admin = admin_connection(settings)
            break
        except pymysql.MySQLError:
            time.sleep(.2)
    if admin is None:
        raise ValueError("等待 MySQL 启动超时；请检查独立实例日志")
    existing = dotenv_values(ADMIN_ENV)
    root_password = existing.get("SCIENCE_MYSQL_ROOT_PASSWORD") or secrets.token_urlsafe(32)
    app_password = settings.mysql_password or secrets.token_urlsafe(32)
    # Credentials stay in ignored env files; no password enters a shell argument.
    with admin, admin.cursor() as cursor:
        if not existing.get("SCIENCE_MYSQL_ROOT_PASSWORD"):
            cursor.execute("ALTER USER 'root'@'localhost' IDENTIFIED BY %s", (root_password,))
            set_key(str(ADMIN_ENV), "SCIENCE_MYSQL_ROOT_PASSWORD", root_password)
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{settings.mysql_database}` CHARACTER SET utf8mb4 COLLATE utf8mb4_bin")
        for host in ("localhost", "127.0.0.1"):
            cursor.execute("CREATE USER IF NOT EXISTS %s@%s IDENTIFIED BY %s", (settings.mysql_user, host, app_password))
            cursor.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, ALTER, INDEX, REFERENCES, CREATE TEMPORARY TABLES ON `{settings.mysql_database}`.* TO %s@%s", (settings.mysql_user, host))
    for key, value in {
        "SCIENCE_STORAGE_BACKEND": "mysql", "SCIENCE_MYSQL_HOST": settings.mysql_host,
        "SCIENCE_MYSQL_PORT": str(settings.mysql_port), "SCIENCE_MYSQL_DATABASE": settings.mysql_database,
        "SCIENCE_MYSQL_USER": settings.mysql_user, "SCIENCE_MYSQL_PASSWORD": app_password,
        "SCIENCE_DATA_DIR": str(settings.data_dir),
    }.items():
        set_key(str(APP_ENV), key, value)
    return mysql_status(replace(settings, mysql_password=app_password))


def stop_mysql(settings):
    # Lifecycle command uses the dedicated instance's stored root credential only.
    if not (STATE_DIR / "my.ini").is_file() or settings.mysql_port == 3306:
        raise ValueError("没有可停止的论文专用 MySQL 实例")
    with admin_connection(settings) as connection, connection.cursor() as cursor:
        cursor.execute("SHUTDOWN")
    return {"stopped": True, "port": settings.mysql_port}


if __name__ == "__main__":
    import json
    print(json.dumps(start_mysql(Settings.from_env()), ensure_ascii=False))
