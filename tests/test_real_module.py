def main():
    from pipeline.llm import get_llm
    from llama_cpp import LlamaGrammar

    grammar = LlamaGrammar.from_string(r'''
root ::= "{\"name\":\"" word "\",\"resource_group\":\"" word "\",\"location\":\"" word "\",\"state\":\"present\"}" |
          "{\"name\":\"" word "\",\"resource_group\":\"" word "\",\"location\":\"" word "\",\"state\":\"absent\"}"

word ::= [a-zA-Z0-9_-]+
''')

    llm = get_llm()

    response = llm(
        """
    Create a virtual network named prod-vnet
    in resource group prod-rg
    located in eastus.
    """,
        grammar=grammar,
        max_tokens=100,
        temperature=0
    )

    print(response["choices"][0]["text"])


if __name__ == "__main__":
    main()
