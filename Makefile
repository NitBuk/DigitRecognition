CXX ?= g++
CXXFLAGS ?= -std=c++17 -Wall -Wextra -Wpedantic -O2
CPPFLAGS ?= -I.

APP := mlpnetwork
TEST_APP := test_digit_recognition
SRC := Activation.cpp Dense.cpp Matrix.cpp MlpNetwork.cpp

.PHONY: all clean test run

all: $(APP)

$(APP): $(SRC) main.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(TEST_APP): tests/test_digit_recognition.cpp $(SRC)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

test: $(TEST_APP)
	./$(TEST_APP)

run: $(APP)
	./$(APP) $(ARGS)

clean:
	rm -f $(APP) $(TEST_APP) *.o
