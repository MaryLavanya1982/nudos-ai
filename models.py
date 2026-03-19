from sqlalchemy import Column, Integer, String, LargeBinary
from database import Base  # Import Base from database.py

class Memory(Base):
    __tablename__ = "memories"

    id = Column(Integer, primary_key=True, index=True)
    content = Column(String, nullable=False)
    embedding = Column(LargeBinary, nullable=False)  # store embeddings as bytes