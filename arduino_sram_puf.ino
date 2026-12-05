#include <Arduino.h>

#define PUF_SIZE 512
// Reserve 512 bytes near the middle/upper SRAM (ATmega328P SRAM: 0x0100 to 0x08FF)
#define PUF_START_ADDR 0x0500 

// .noinit prevents the compiler from zeroing this array on boot
uint8_t puf_buffer[PUF_SIZE] __attribute__((section(".noinit")));

// Runs immediately at hardware reset BEFORE .data and .bss initialization
void capture_sram_puf(void) __attribute__((naked)) __attribute__((section(".init3")));
void capture_sram_puf(void) {
  uint8_t *src = (uint8_t *)PUF_START_ADDR;
  for (uint16_t i = 0; i < PUF_SIZE; i++) {
    puf_buffer[i] = src[i];
  }
}

void setup() {
  Serial.begin(115200);
  while (!Serial) { ; } // Wait for serial connection
}

void loop() {
  // Wait for server command: "CHAL:<nonce>\n"
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd.startsWith("CHAL:")) {
      uint8_t nonce = (uint8_t)cmd.substring(5).toInt();

      Serial.print("RESP:");
      for (uint16_t i = 0; i < PUF_SIZE; i++) {
        // XOR with nonce to prevent simple static replay, server reverses this
        uint8_t masked_byte = puf_buffer[i] ^ nonce;
        if (masked_byte < 0x10) Serial.print("0");
        Serial.print(masked_byte, HEX);
      }
      Serial.println();
    }
  }
}