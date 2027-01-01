import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from ajuste_fino_informes_periciales import train
from ajuste_fino_informes_periciales.config.input_config import InputConfig


class TokenizadorCaracteres:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, texto, return_tensors=None, **kwargs):
        ids = [ord(caracter) % 128 for caracter in texto]
        return {'input_ids': torch.tensor([ids]) if return_tensors else ids}

    def apply_chat_template(self, mensajes, **kwargs):
        ids = self(mensajes[0]['content'], return_tensors='pt')['input_ids']

        class Entrada(dict):
            def to(self, dispositivo):
                return self

        return Entrada(input_ids=ids, attention_mask=torch.ones_like(ids))

    def decode(self, ids, **kwargs):
        return ''.join(chr(int(i)) for i in ids)

    def save_pretrained(self, ruta):
        pass


class ReproducibilidadTest(unittest.TestCase):
    """Ejecuta ``train.entrenar`` completo con un modelo diminuto en CPU."""

    def setUp(self):
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
        )

    def _ejecutar(self, semilla, evaluate_base=True):
        torch.manual_seed(0)
        modelo = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )).eval()
        torch.seed()

        constructor = SimpleNamespace(
            formato_salida=SimpleNamespace(validar_salida=json.loads),
            mensajes=lambda informe, **kwargs: [{'content': informe}],
        )
        constructor.para = lambda dimension_ids: constructor
        casos = [
            {'informe': f'{i}.md', 'path': f'{i}.md', 'markdown': f'Informe {i}',
             'salida': {'a': 'b'}}
            for i in range(2)
        ]
        configuracion = InputConfig.model_validate({
            'executions': {
                'evaluate_base': evaluate_base,
                'train_lora': True,
                'evaluate_lora': True,
            },
            'model': {
                'model_name': 'diminuto',
                'output_tokens': 12,
                'model_temperature': 1.0,
                'model_seed': semilla,
            },
            'training': {
                'epochs': 2,
                'learning_rate': 0.01,
                'lora_rank': 2,
                'lora_alpha': 4,
                'lora_dropout': 0.5,
                'offload_activations': False,
            },
            'generation': {'regenerate_synthetic_data': False},
            'output': {},
        })
        with (
            mock.patch.object(train, 'preparar_datos', return_value=(casos, casos)),
            mock.patch.object(train, 'PromptManager', return_value=constructor),
            mock.patch.object(train, 'PromptTokensStats'),
            mock.patch.object(train, 'GestorModelo') as gestor,
            mock.patch.object(train, 'settings'),
            mock.patch.object(train, '_finalizar_evaluacion') as finalizar,
            mock.patch('peft.PeftModel.save_pretrained'),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            gestor.return_value.cargar.return_value = SimpleNamespace(
                modelo=modelo, tokenizador=TokenizadorCaracteres(),
                modo_memoria='ram', dispositivo='cpu', max_tokens_prompt=200,
            )
            train.entrenar(configuracion)
        pesos = torch.cat([
            parametro.detach().flatten()
            for nombre, parametro in modelo.named_parameters()
            if 'lora_' in nombre
        ])
        textos = {
            comparacion['abreviatura']: [
                fila['texto'] for fila in comparacion['resultados']
            ]
            for comparacion in finalizar.call_args.args[1]
        }
        return pesos, textos

    def test_misma_semilla_repite_entrenamiento_e_inferencia(self):
        pesos, textos = self._ejecutar(1)
        pesos_repetidos, textos_repetidos = self._ejecutar(1)
        pesos_otra, textos_otra = self._ejecutar(2)

        self.assertTrue(torch.equal(pesos, pesos_repetidos))
        self.assertEqual(textos, textos_repetidos)
        self.assertFalse(torch.equal(pesos, pesos_otra))
        self.assertNotEqual(textos['BASE'], textos_otra['BASE'])

    def test_evaluar_el_modelo_base_no_altera_el_resultado_de_lora(self):
        pesos, textos = self._ejecutar(1)
        pesos_sin_base, textos_sin_base = self._ejecutar(1, evaluate_base=False)

        self.assertTrue(torch.equal(pesos, pesos_sin_base))
        self.assertEqual(textos['LORA'], textos_sin_base['LORA'])


if __name__ == '__main__':
    unittest.main()
