import os
from typing import List, Dict, Any, Optional
import pyodbc
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from langchain.schema import Document
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class SQLServerConnector:
    """
    A class to handle SQL Server connections and data retrieval.
    """
    def __init__(self, connection_string: str = None):
        """
        Initialize SQL Server connection.
        
        Args:
            connection_string: Optional SQLAlchemy connection string.
                             If not provided, will use environment variables.
        """
        self.connection_string = connection_string or self._get_connection_string()
        self.engine = None
        self.Session = None

    def _get_connection_string(self) -> str:
        """
        Construct connection string from environment variables.
        
        Returns:
            str: SQLAlchemy connection string
        """
        server = os.getenv('SQL_SERVER')
        database = os.getenv('SQL_DATABASE')
        username = os.getenv('SQL_USERNAME')
        password = os.getenv('SQL_PASSWORD')
        driver = os.getenv('SQL_DRIVER', '{ODBC Driver 17 for SQL Server}')
        
        if not all([server, database]):
            raise ValueError("Missing required environment variables for database connection")
            
        if username and password:
            return f"mssql+pyodbc://{username}:{password}@{server}/{database}?driver={driver}"
        else:
            return f"mssql+pyodbc://{server}/{database}?trusted_connection=yes&driver={driver}"

    def connect(self):
        """Establish database connection."""
        try:
            self.engine = create_engine(self.connection_string)
            self.Session = sessionmaker(bind=self.engine)
            print("Successfully connected to SQL Server")
            return True
        except Exception as e:
            print(f"Error connecting to SQL Server: {e}")
            raise

    def execute_query(self, query: str, params: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Execute a SQL query and return results as a list of dictionaries.
        
        Args:
            query: SQL query string
            params: Optional parameters for parameterized queries
            
        Returns:
            List of dictionaries representing query results
        """
        if not self.engine:
            self.connect()
            
        results = []
        try:
            with self.engine.connect() as connection:
                result = connection.execute(text(query), params or {})
                columns = result.keys()
                for row in result:
                    results.append(dict(zip(columns, row)))
            return results
        except Exception as e:
            print(f"Error executing query: {e}")
            raise

def create_documents_from_query_results(results: List[Dict[str, Any]], 
                                      content_columns: List[str],
                                      metadata_columns: List[str] = None) -> List[Document]:
    """
    Convert query results into LangChain Document objects.
    
    Args:
        results: List of dictionaries from SQL query results
        content_columns: List of column names to include in the document content
        metadata_columns: List of column names to include in metadata (defaults to all columns)
        
    Returns:
        List of LangChain Document objects
    """
    documents = []
    
    for row in results:
        # Combine specified columns into document content
        content_parts = [str(row[col]) for col in content_columns if col in row]
        content = "\n".join(content_parts)
        
        # Include all columns in metadata by default, or filter by metadata_columns if provided
        metadata = {k: str(v) for k, v in row.items() if not metadata_columns or k in metadata_columns}
        
        documents.append(Document(page_content=content, metadata=metadata))
    
    return documents

def main():
    # Example usage
    try:
        # Initialize connector (will use environment variables by default)
        connector = SQLServerConnector()
        
        # Example query (replace with your actual table and columns)
        query = """
        SELECT TOP 10 *
        FROM YourTableName
        WHERE SomeColumn IS NOT NULL
        """
        
        # Execute query
        results = connector.execute_query(query)
        
        if not results:
            print("No results found.")
            return
            
        # Convert to documents (specify which columns to include in content)
        documents = create_documents_from_query_results(
            results,
            content_columns=['Title', 'Content', 'Description'],  # Adjust these column names
            metadata_columns=['Id', 'CreatedDate', 'Source']     # Adjust these column names
        )
        
        print(f"Successfully created {len(documents)} documents from query results.")
        return documents
        
    except Exception as e:
        print(f"An error occurred: {e}")
        return []

if __name__ == "__main__":
    main()
