from langchain_core.prompts import PromptTemplate,load_prompt


# if we run this file using python prompt_template.py it will create a template.json file in the same directory
template=PromptTemplate(template='''Summarize the research paper "{paper_input}" in a {style_input} style with a {length_input} length. Provide key insights and contributions of the paper.''',
                        input_variables=["paper_input", "style_input", "length_input"],validate_template=True)

template.save("template.json")