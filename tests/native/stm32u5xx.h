#pragma once
#include <cstdint>
struct USART_TypeDef { uint32_t CR1, ICR; };
#define USART_CR1_UE 1
#define USART_CR1_FIFOEN 2
#define USART_ICR_ORECF 1
#define USART_ICR_FECF 2
#define USART_ICR_NECF 4
#define USART_ICR_PECF 8
