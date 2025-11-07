from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

# from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

load_dotenv()


def simple_ai_request():
    information = """
    Stepan Andriyovych Bandera (1 January 1909 – 15 October 1959) was a Ukrainian far-right leader of the radical militant faction of the Organization of Ukrainian Nationalists, the OUN-B.[2][3]
    Bandera was born in Austria-Hungary, in Galicia, into the family of a priest of the Ukrainian Greek Catholic Church, and grew up in Poland.[4] Involved in nationalist organisations from a young age, he joined the Ukrainian Military Organisation in 1924. In 1931, he became head of propaganda of the Organisation of Ukrainian Nationalists (OUN), and later became head of the OUN for Poland in 1932. In 1934, he organised the assassination of the Polish interior minister, Bronisław Pieracki, and was sentenced to death after being convicted of terrorism, subsequently commuted to life imprisonment.
    Bandera was freed from prison in 1939 following the invasion of Poland, and moved to Kraków. In 1940, he became head of the radical faction of the OUN, the OUN-B. On 22 June 1941, the same day as Operation Barbarossa, the German invasion of the Soviet Union, he formed the Ukrainian National Committee. The head of the Committee, Yaroslav Stetsko, announced the creation of a Ukrainian state on 30 June 1941, in German-captured Lviv. The proclamation pledged to work with Nazi Germany.[5] The Germans disapproved of the proclamation, and for his refusal to rescind the decree, Bandera was arrested by the Gestapo and sent to a concentration camp. He was released in September 1944 by the Germans in the hope that he could fight the Soviet advance. Bandera negotiated with the Nazis to create the Ukrainian National Army and the Ukrainian National Committee in March 1945.[6] After the war, Bandera settled with his family in West Germany. In 1959, Bandera was assassinated by a KGB agent in Munich.[7][8]
    Bandera remains a highly controversial figure in Ukraine.[9] Many Ukrainians hail him as an example,[10][11] or as a martyred liberation fighter,[12] while other Ukrainians, particularly in the south and east, condemn him as a fascist,[13] or Nazi collaborator,[10] whose followers, called Banderites, were responsible for massacres of Polish and Jewish civilians during World War II.[14][15] On 22 January 2010, Viktor Yushchenko, the president of Ukraine, awarded Bandera the posthumous title of Hero of Ukraine, which was widely condemned. The award was annulled in 2011 given that Stepan Bandera was never a Ukrainian citizen.[16] The controversy regarding Bandera's legacy gained further prominence following the Russian invasion of Ukraine in 2022.
    """

    summary_template = """
    Given the information {information} about the person I want you to create
    1. Concise summary
    2. 2 interesting facts about the person:
    """
    summary_promt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    # llm = ChatOpenAI(model_name="gpt-4o", temperature=0)
    llm = ChatOllama(model="gemma3:270m", temperature=0)
    chain = summary_promt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    simple_ai_request()
