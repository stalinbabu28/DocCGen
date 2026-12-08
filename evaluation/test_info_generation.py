def main():
    from pipeline.llm import get_llm
    from pipeline.config import current

    from pipeline.schema_extractor import (
        extract_schema
    )

    from pipeline.grammar_builder import (
        build_grammar
    )

    from llama_cpp import (
        LlamaGrammar
    )


    llm = get_llm()

    schema = extract_schema(
        str(current().docs_root / "azure.azcollection.azure_rm_virtualnetwork_info.json")
    )

    fields = [
        "name"
    ]

    grammar_text = build_grammar(
        schema,
        include_fields=fields
    )

    print("=" * 80)
    print(grammar_text)
    print("=" * 80)

    grammar = LlamaGrammar.from_string(
        grammar_text
    )

    query = (
        "show details of virtual network "
        "prod-vnet"
    )

    response = llm(
        f"""
    User request:

    {query}

    Output JSON:
    """,
        grammar=grammar,
        temperature=0,
        max_tokens=128
    )

    print(
        response["choices"][0]["text"]
    )


if __name__ == "__main__":
    main()
