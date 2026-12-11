package sample

import "strings"

type Config struct {
	Root string
}

func Parse(input string) []string {
	return strings.Split(input, ",")
}

func (c Config) Label() string {
	return c.Root
}
