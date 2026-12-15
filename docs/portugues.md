# FonLume 4 · Estúdio de voz

Pressione **Enter**, fale e pressione **Enter** de novo. Compare a transcrição com a sugestão e clique em **Mostrar mudanças** para conferir o que saiu. O botão **Cohere** processa o mesmo áudio com o reconhecedor original, sem pedir outra gravação.

![O reconhecimento de voz ouviu terça, perdão, quinta. A sugestão manteve quinta de manhã.](estudio.png)

## Como rodar

Em um Mac com Apple Silicon e [uv](https://docs.astral.sh/uv/getting-started/installation/), rode os comandos abaixo. Mantivemos o endereço da versão anterior. A versão atual baixa o FonLume 4.

```sh
git clone https://github.com/davi-1337/fonlume-3-demo.git
cd fonlume-3-demo
uv run --locked demo.py
```

Se já tiver o repositório, entre na pasta, rode `git pull --ff-only` e depois `uv run --locked demo.py`. Os 25 arquivos dos modelos ocupam 4,80 GB. A demo confere o tamanho e o SHA-256 de cada um. Os downloads ficam em `~/.cache/fonlume-4`. A instalação também pode aproveitar os pesos verificados de uma pasta `nexo-model` ao lado.

O navegador abre uma página local. Permita o microfone, escolha o idioma da fala e grave até 35 segundos. Para testar sem microfone, clique em **Testar exemplo** ou **Importar áudio**. O botão **EN** troca a interface. **Esc** cancela a gravação e **Ctrl+C** no terminal encerra a demo. Depois da instalação, `uv run --locked --offline demo.py --offline` funciona sem internet.

## O que conferir

A onda acompanha o volume. Os painéis mostram amostras dos pesos e contam chamadas aos modelos. Clique em um mapa para ver a camada, a projeção e o valor de cada posição da amostra. Os pesos ficam fixos durante o teste. O botão de decisão abre o classificador do corretor.

O resultado provisório pode mudar ao terminar a gravação. O corretor recebe a transcrição completa e pode mantê-la, reescrevê-la ou omiti-la. Se uma revisão parecer ter perdido um trecho, a demo exibe o original com um aviso. Confira nomes, datas, números e condições. Use **Limpar sessão** para descartar o conteúdo. Áudio e texto ficam no Mac.

No teste público de correção em inglês, o sistema com verificação acertou 64 de 190 edições e preservou 164 de 184 textos limpos. A verificação surgiu depois de observar falhas nesse conjunto. A adaptação de voz ainda não mostrou vantagem consistente sobre a base. [Veja os dados, os pesos e os limites](https://huggingface.co/collections/davia1337/fonlume-4-6b2096cc96a09ce3b5ced3a5).

## Pelo terminal

```sh
uv run --locked demo.py --text "Vamos entregar na terça, quer dizer, na quinta, com três, na verdade quatro pessoas."
uv run --locked demo.py --check exemplo.wav --language pt --voice both
```

O segundo comando usa um áudio seu. Os dois imprimem o resultado no terminal. A [documentação em inglês](../README.md) inclui as opções de teste e os créditos.
