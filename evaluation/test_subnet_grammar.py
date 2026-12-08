from pipeline.config import current

from pipeline.schema_extractor import extract_schema
from pipeline.extract_params_grammar import (
    generate_constrained_json
)

schema = extract_schema(
    str(current().docs_root / "azure.azcollection.azure_rm_subnet.json")
)

query = (
    "create subnet backend-subnet "
    "in virtual network prod-vnet "
    "resource group prod-rg"
)

result = generate_constrained_json(
    query,
    schema
)

print(result)