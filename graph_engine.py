from neo4j import GraphDatabase

class GraphEngine:
    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="password"):
        print("[LOADING] Connecting to Neo4j Graph Database...")

        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def ingest_structured_data(self, doc_id: str, extracted_data):
        """Creates nodes and relationships based on your ExtractedData."""

        print(f"\n Graphing Document: {doc_id}")

        query = """
        MERGE (d:Document {id: $doc_id})
        MERGE (c:Category {name: $classification})
        MERGE (d)-[:CLASSIFIED_AS]->(c)
        """

        parameters = {
            'doc_id': doc_id,
            'classification': extracted_data.classification
        }

        with self.driver.session() as session:
            session.run(query, parameters)

            if getattr(extracted_data, 'manual_tags', None):
                doc_type = extracted_data.manual_tags.get('Document_Type')
                
                if doc_type:
                    type_query = """
                    MATCH (d:Document {id: $doc_id})
                    MERGE (t:SpecificType {name: $doc_type})
                    MERGE (d)-[:IS_TYPE]->(t)
                    """
                    session.run(type_query, {'doc_id': doc_id, 'doc_type': doc_type})
                    print(f"    -> Linked Specific Type: {doc_type}")

            if extracted_data.entities:
                for key, value in extracted_data.entities.items():
                    if not value: 
                        continue
                        
                    entity_query = f"""
                    MATCH (d:Document {{id: $doc_id}})
                    MERGE (e:Entity {{type: $key, value: $value}})
                    MERGE (d)-[:HAS_ENTITY]->(e)
                    """
                    session.run(entity_query, {'doc_id': doc_id, 'key': key, 'value': str(value)})
                    print(f"    -> Linked Entity: {key} = {value}")

            print("[SUCCESS] Data mapped into Neo4j Knowledge Graph.")
                