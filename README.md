# EMILLION (win-rl)

Robô de **aprendizado por reforço** que estuda o mini índice (WIN) da B3 em gráfico de 5 minutos e opera
1 contrato numa **conta DEMO** do MetaTrader 5. Cinco "traders" (redes neurais) estudam sozinhos, 24 horas
por dia, e o **Emillion** só entra no mercado quando 4 deles concordam. Tudo isso aparece num escritório 3D
no navegador: os traders nas mesas, a rede neural de cada um num telão e a operação ao vivo numa TV.

> **É um projeto de estudo de IA e programação, não uma recomendação de investimento.** O robô ainda **não
> provou vantagem estatística**. Por padrão ele se recusa a operar conta real, e só deveria chegar perto de
> uma depois de passar no checklist do forward test (veja [Caminho para a conta real](#caminho-para-a-conta-real)).
> Resultado de backtest não garante resultado futuro.

---

## O que você vai ver

| Endereço | O quê |
|---|---|
| http://localhost:8877 | **Escritório 3D do treino.** Traders estudando, telão com a rede neural ao vivo, TV com as provas de cada rodada. Clique numa TV para ver em tela cheia. WASD anda, Q/E sobe e desce, arrastar gira. |
| http://localhost:8878 | **Forward test na conta demo.** O time congelado operando o mercado de verdade. Fora do horário do pregão, mostra o último pregão. |
| `/time.html` (nas duas portas) | Painel com gráficos, rodadas e pregões anteriores. |

## Requisitos

- **Windows 10 ou 11, 64 bits.** A biblioteca do MetaTrader 5 para Python só existe para Windows.
- **MetaTrader 5** de uma corretora que tenha o mini índice (`WIN$N`) e o mini dólar (`WDO$N`), com uma **conta demo**.
  Foi desenvolvido na Clear.
- ~3 GB livres em disco e internet na instalação (o PyTorch tem ~300 MB).
- PC ligado o máximo possível: o treino usa a CPU inteira, mas em prioridade baixa, então dá para usar o PC normalmente.

---

## Instalação (passo a passo)

### 1. Baixe o projeto

No GitHub, clique em **Code → Download ZIP** e extraia numa pasta **sem acento e sem espaço**, por exemplo `C:\EMILLION`.
Quem usa git pode clonar: `git clone https://github.com/ailtonandrade/win-rl.git`.

### 2. Prepare o MetaTrader 5

1. Instale o MT5 pelo site da sua corretora e abra uma **conta demo** (geralmente é grátis, pelo próprio MT5 ou pelo site).
2. Faça login na conta demo e marque **"Salvar senha"**: o robô precisa do MT5 logado sozinho depois de reiniciar o PC.
3. Em **Ferramentas → Opções**:
   - aba **Gráficos**: em **"Máx. barras no gráfico"**, escolha **Ilimitado** (senão o histórico vem curto);
   - aba **Expert Advisors**: **marque** "Permitir negociação algorítmica" e **desmarque** a opção que desabilita a
     negociação algorítmica pela API Python externa.
4. Na barra de ferramentas, deixe o botão **Algo Trading** ligado (ícone verde).
5. Abra um gráfico do `WIN$N` uma vez, para o MT5 baixar o histórico.

### 3. Rode o `instalar.bat`

Dê dois cliques no **`instalar.bat`**. Ele:

1. baixa o `uv` (gerenciador de pacotes), se o PC ainda não tiver;
2. instala o **Python 3.12 dentro da pasta do projeto** (`.python\`), sem mexer em nenhum Python do sistema;
3. instala as bibliotecas (PyTorch para CPU, stable-baselines3, MetaTrader5...) em `.venv\`;
4. encontra o MT5 instalado;
5. cria o atalho **"Escritorio Emillion"** na área de trabalho;
6. pergunta se deve **ligar o início automático** com o Windows e se já pode **abrir tudo**.

Pode rodar de novo quando quiser: ele só completa o que faltar.

> Se o Windows mostrar "O Windows protegeu o computador", clique em **Mais informações → Executar assim mesmo**.
> Se o Firewall perguntar sobre o Python, permita em **redes privadas** (só é preciso para abrir de outro aparelho).

Pronto: em cerca de 1 minuto o escritório abre em http://localhost:8877.

---

## O que esperar nos primeiros dias

1. **Treino do zero.** O time nasce sem saber nada. Cada rodada leva ~25 minutos, e são precisas **dezenas de
   rodadas** (um ou dois dias de PC ligado) até ele ficar estável. No começo é normal perder muito na prova.
2. **O demo fica esperando.** O forward test só começa depois que você **congela** um time (passo seguinte).
   Até lá, a janela "EMILLION demo" só escreve no log que está aguardando.
3. **Congele quando a prova estabilizar.** Quando a TV de provas parar de mudar muito entre as rodadas, rode:
   ```
   .venv\Scripts\python scripts\congelar_demo.py
   ```
   Isso copia os campeões atuais para `team_demo\`. Na primeira vez, a janela do demo pega o time em até 10 minutos.
   Para **recongelar** com o demo já operando, feche todas as janelas EMILLION e rode `iniciar_tudo.bat` de novo
   (ou reinicie o PC). Recongelar **zera a contagem** do forward test.

## Uso no dia a dia

| Arquivo | Para quê |
|---|---|
| `iniciar_tudo.bat` | Sobe tudo: MT5, treino, demo e gravador de fluxo (cada um na sua janela, minimizada). Se algo cair, sobe de novo sozinho. |
| `ligar_autostart.bat` / `desligar_autostart.bat` | Liga ou desliga o início automático no logon do Windows (tarefa **EMILLION** no Agendador). |
| `instalar.bat` | Instala ou completa a instalação. |
| `run.bat` | Roda só o `megazord.ini`, uma vez (para testes). |

**As janelas** (todas começam com "EMILLION"):

- **treino**: rodadas de estudo. Alterna `megazord.ini` (só gráfico) e `megazord_m5x.ini` (com contexto de dólar,
  juros e índice cheio; vem **pausado** porque perdeu do só-gráfico).
- **demo**: o time congelado operando a conta demo (`megazord_demo.ini`).
- **fluxo**: grava os negócios (com o lado agressor) e o book de ofertas do WIN e do WDO em `data\fluxo\`. A corretora só
  guarda cerca de 1 dia disso, então esse histórico só existe se você gravar. É matéria-prima para o futuro.

**Para parar:** feche as janelas EMILLION. Na janela do demo, aperte **Ctrl+C antes**, para ele zerar a posição.
Botão de pânico: criar um arquivo chamado **`PARAR`** (sem extensão) na pasta do projeto faz o robô zerar e não entrar
mais até o arquivo ser apagado.

**Logs:** tudo fica em `logs\`. As ordens enviadas ficam em `logs\ordens_AAAA-MM-DD.csv`.

### Abrir de outro aparelho (celular, notebook)

Com `ACESSO_REDE = true` nos `.ini` (é o padrão), o painel também responde pelo IP do PC na rede de casa, por exemplo
`http://192.168.0.10:8877`. O painel é **só leitura**: ninguém consegue mandar ordem por ele. Se não abrir, a rede
Wi-Fi precisa estar como **Privada** e o firewall precisa liberar as portas. Num PowerShell **como administrador**:

```
New-NetFirewallRule -DisplayName "EMILLION painel" -Direction Inbound -Protocol TCP -LocalPort 8877,8878 -Action Allow -Profile Private -RemoteAddress LocalSubnet
```

---

## Configuração (`.ini`)

Cada `.ini` é um "programa" do robô; as linhas com `;` são comentários explicando cada opção. Os principais:

| Opção | O que faz |
|---|---|
| `MODO` | `treino` (estuda), `replay` (assiste os campeões jogando pregões passados) ou `ao_vivo` (vota a cada candle) |
| `TIMEFRAME` | `M5` (padrão, ~3,5 anos de histórico) ou `M1` |
| `VOTOS_PARA_ENTRAR` / `VOTOS_PARA_MANTER` | Quantos dos 5 traders precisam concordar para entrar (4) e para continuar posicionado (2) |
| `MAX_HOLD` | Tempo máximo posicionado, em candles (12 em M5 = 1 hora) |
| `PERDA_GRANDE_PTS` / `PESO_PERDA_GRANDE` | No aprendizado, a parte de uma perda que passa de 400 pts conta em dobro (ensina a evitar perdas grandes) |
| `PASTA_TIME` | Onde fica o time: `team_m5`, `team_m5x`, `team_demo` |
| `ENVIAR_ORDENS` | `true` manda ordens no MT5 (só no `megazord_demo.ini`) |
| `PERMITIR_CONTA_REAL` | `false` (padrão) recusa qualquer conta que não seja demo |
| `PERDA_MAX_DIA_RS`, `MAX_ORDENS_DIA`, `STOP_EMERGENCIA_PTS`, `ZERAR_ANTES_MIN` | Travas de risco da operação |
| `PAUSADO` | `true` faz o `iniciar_tudo.bat` pular este `.ini` |
| `PORTA`, `ACESSO_REDE` | Porta do painel e se ele abre pela rede de casa |

---

## Caminho para a conta real

Backtest não basta: o robô precisa provar resultado em pregões que acontecem **depois** de ele estar pronto.

1. Congele um time (`congelar_demo.py`) e deixe o demo rodar.
2. Acompanhe com o relatório, a partir da data do congelamento:
   ```
   .venv\Scripts\python scripts\relatorio_demo.py AAAA-MM-DD
   ```
   Ele lê do MT5 os negócios reais do Emillion na demo e mostra o checklist: **pelo menos 60 pregões**, resultado
   líquido positivo, fator de lucro ≥ 1,3, pelo menos metade dos dias positivos, t ≥ 2 e queda máxima menor que o lucro.
3. Só depois de **todos** os itens passarem dá para pensar em conta real. Para ligar existem duas travas de propósito:
   `PERMITIR_CONTA_REAL = true` **e** digitar o número da conta na janela a cada início. As telas mostram "🔴 CONTA REAL".

---

## Como funciona por dentro

- **Aprendizado por reforço (PPO, stable-baselines3).** Cada episódio é um pregão. A cada candle de 5 minutos o trader
  escolhe ficar de fora, comprar ou vender, e a recompensa é o resultado em pontos já descontados os custos.
- **Rede neural:** 2 camadas ocultas de 128 neurônios, ~45 mil parâmetros (~180 KB de pesos). O arquivo não cresce
  com o aprendizado: o que muda é o valor dos pesos.
- **5 traders independentes**, cada um com uma taxa de aprendizado diferente. Cada um tem um **aprendiz** (o que acabou
  de estudar) e um **campeão** (o que vota).
- **Promoção por mérito:** o aprendiz só substitui o campeão se ganhar dele dia a dia nos pregões de validação, com
  força estatística (teste t pareado), dando lucro real e sem perdas grandes.
- **Dados:** 60% do histórico para estudo, 20% para validação e o resto para a prova final, separados **por data**:
  a prova é sempre em pregões que nenhum trader estudou.
- **Contas-sombra:** cada trader também tem uma conta imaginária, com quanto ele faria operando sozinho. Aparece no
  ranking e mostra quem está puxando o time.
- **Custos assumidos:** 9 pts por ida e volta (meio spread medido + taxas estimadas, em `winrl/backtest.py`).

## Estrutura

| Caminho | O quê |
|---|---|
| `winrl/env.py` | Ambiente Gymnasium: 1 episódio = 1 pregão, custos, zeragem no fim do dia, penalidades do aprendizado |
| `winrl/features.py` | O que o trader "enxerga" (mesmo código no treino e ao vivo) |
| `winrl/team.py` | Configuração (`.ini`), traders, votação do Emillion |
| `winrl/live_team.py`, `winrl/broker.py` | Operação ao vivo no MT5 e as travas de segurança das ordens |
| `winrl/brain.py` | Raio-x da rede neural mostrado no telão |
| `scripts/run.py` | Ponto de entrada: treino, replay e ao vivo |
| `scripts/team_round.py` | Uma rodada de estudo de um trader |
| `scripts/painel.py` | Servidor do escritório e do painel |
| `scripts/export_rates.py` | Baixa o histórico do MT5 e acumula em `data\` |
| `scripts/gravar_fluxo.py` | Gravador de negócios e book |
| `scripts/congelar_demo.py`, `scripts/relatorio_demo.py` | Forward test |
| `scripts/comparar_times.py` | Compara dois times nos mesmos pregões |
| `dashboard/` | Escritório 3D (`escritorio.html`, Three.js) e painel (`time.html`) |

Não vão para o GitHub, porque são gerados na sua máquina: `data\` (histórico), `team_*\` (cérebros treinados),
`logs\`, `.python\`, `.venv\` e `.uv\`.

## Solução de problemas

| Sintoma | O que fazer |
|---|---|
| "Authorization failed" no log | O MT5 não está logado. Abra, faça login na conta demo e marque "Salvar senha". |
| Ordens recusadas / "Algo Trading DESLIGADO" | Ligue o botão Algo Trading e confira as opções da aba Expert Advisors (passo 2.3). |
| Escritório mostra "SEM DADOS" | O treino ainda não terminou a primeira etapa; espere alguns minutos. Veja `logs\autostart.log`. |
| Histórico curto (poucos pregões) | "Máx. barras no gráfico" em Ilimitado no MT5, depois rode `atualizar_dados.bat`. |
| Demo parado em "aguardando um time congelado" | Rode `scripts\congelar_demo.py` (veja "O que esperar"). |
| Escritório travando | O treino usa a CPU inteira (em prioridade baixa). Feche outros programas pesados ou o telão da rede em tela cheia. |
| Quero recomeçar o treino do zero | Feche as janelas e apague a pasta `team_m5\`. |
