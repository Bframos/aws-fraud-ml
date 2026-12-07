"""Pré-processador de registos para o SageMaker Model Monitor.

O endpoint recebe {"instances": [{feature: valor, ...}]} (JSON aninhado) e o Model Monitor só percebe tabelas planas.
Este ficheiro diz-lhe como transformar cada registo capturado numa linha {feature: valor}.
É passado ao monitor com record_preprocessor_script=. A função tem de se chamar preprocess_handler.
"""
import json


def preprocess_handler(inference_record):
    data = inference_record.endpoint_input.data
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    inst = json.loads(data)["instances"][0]  # o nosso tráfego envia 1 transação por pedido
    return {str(k): v for k, v in inst.items()}
