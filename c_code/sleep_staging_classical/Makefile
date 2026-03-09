# Makefile for sleep staging classical feature extraction C library
# ================================================================

CC       = gcc
CFLAGS   = -Wall -Wextra -O2 -std=c11
LDFLAGS  = -lm

# Source files
SRCS = sleep_dsp.c \
       sleep_cache.c \
       sleep_features.c \
       features/motion_features.c \
       features/heart_rate_features.c \
       features/respiratory_features.c

OBJS = $(SRCS:.c=.o)

# Targets
LIB  = libsleep_features.a
TEST = test_sleep_features

.PHONY: all clean test

all: $(LIB)

# Static library
$(LIB): $(OBJS)
	ar rcs $@ $^

# Object files
%.o: %.c
	$(CC) $(CFLAGS) -I. -c $< -o $@

# Test executable
test: $(TEST)
	./$(TEST)

$(TEST): test_sleep_features.c $(LIB)
	$(CC) $(CFLAGS) -I. $< -L. -lsleep_features $(LDFLAGS) -o $@

clean:
	rm -f $(OBJS) $(LIB) $(TEST)
