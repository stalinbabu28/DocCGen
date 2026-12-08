def main():
    from pipeline.llm import get_llm
    from llama_cpp import LlamaGrammar


    llm = get_llm()

    grammar_text = r'''
root ::= "{\"name\":\"" word "\",\"resource_group\":\"" word "\"}"
word ::= [a-zA-Z0-9_.-]+
'''

    grammar = LlamaGrammar.from_string(
        grammar_text
    )

    prompt = """
Could you generate ansible code for assigning a VM with 4gb ram
"""

    response = llm(
        prompt,
        grammar=grammar,
        max_tokens=100,
        temperature=0
    )

    print(response["choices"][0]["text"])


if __name__ == "__main__":
    main()
