import sqlite3
import pandas as pd
from typing import Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, db_path: str = "data/f1_strategy.db"):
        self.db_path = db_path
        self._ensure_db_dir()
    
    def _ensure_db_dir(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def save_dataframe(self, df: pd.DataFrame, table_name: str, if_exists: str = "replace"):
        """
        Save a pandas DataFrame to a SQLite table. Handles list/dict columns by converting to string.
        """
        if df.empty:
            logger.warning(f"DataFrame for {table_name} is empty. Skipping save.")
            return

        conn = self.get_connection()
        try:
            # Convert list/dict columns to strings
            df_save = df.copy()
            for col in df_save.columns:
                if df_save[col].apply(lambda x: isinstance(x, (list, dict))).any():
                    df_save[col] = df_save[col].astype(str)
            
            df_save.to_sql(table_name, conn, if_exists=if_exists, index=False)
            logger.info(f"Saved {len(df_save)} rows to table '{table_name}'.")
        except Exception as e:
            logger.error(f"Error saving to table {table_name}: {e}")
        finally:
            conn.close()

    def query(self, query: str) -> pd.DataFrame:
        """
        Execute a SQL query and return the result as a DataFrame.
        """
        conn = self.get_connection()
        try:
            return pd.read_sql_query(query, conn)
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            return pd.DataFrame()
        finally:
            conn.close()
