from setuptools import setup, find_packages

setup(
    name="document_chatbot",
    version="1.0.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "fastapi",
        "uvicorn",
        "python-multipart",
        "redis",
        "openai",
        "PyMuPDF",
        "langchain",
        "sentence-transformers",
        "markdownify",
        "beautifulsoup4",
        "pymilvus",
        "python-dotenv",
        "python-docx",
        "pdfplumber",
        "numpy",
        "pandas",
        "websockets"
    ],
)