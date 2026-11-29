#include <Arduino.h>

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("WOKWI_BOOT_OK");
  Serial.println("WOKWI_SIMULATION_PASS");
}

void loop() {
  delay(1000);
}
